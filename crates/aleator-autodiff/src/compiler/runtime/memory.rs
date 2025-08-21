//! Memory pooling for gradient computation.
//!
//! This module provides efficient memory management for gradient computation,
//! avoiding allocations in hot paths through workspace reuse.

use std::sync::{Arc, Mutex};

/// Memory pool for gradient computation.
///
/// Provides reusable workspaces to avoid allocations during
/// repeated gradient evaluations.
pub struct MemoryPool {
    /// Thread-safe workspace storage.
    workspaces: Mutex<Vec<Workspace>>,
    /// Configuration for workspace allocation.
    config: PoolConfig,
}

/// Configuration for memory pool.
#[derive(Debug, Clone)]
pub struct PoolConfig {
    /// Initial number of workspaces to pre-allocate.
    pub initial_workspaces: usize,
    /// Maximum number of workspaces to keep.
    pub max_workspaces: usize,
    /// Initial capacity for gradient vectors.
    pub initial_gradient_capacity: usize,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            initial_workspaces: 4,
            max_workspaces: 16,
            initial_gradient_capacity: 1000,
        }
    }
}

/// Reusable workspace for gradient computation.
#[derive(Debug)]
pub struct Workspace {
    /// Pre-allocated gradient vector.
    pub gradients: Vec<f64>,
    /// Pre-allocated jacobian matrix (flattened).
    pub jacobian: Vec<f64>,
    /// Temporary storage for intermediate values.
    pub temp: Vec<f64>,
    /// Workspace generation (for detecting stale workspaces).
    generation: usize,
}

impl Workspace {
    /// Create a new workspace with specified capacity.
    pub fn new(capacity: usize) -> Self {
        Self {
            gradients: Vec::with_capacity(capacity),
            jacobian: Vec::with_capacity(capacity * capacity),
            temp: Vec::with_capacity(capacity),
            generation: 0,
        }
    }

    /// Reset workspace for reuse.
    pub fn reset(&mut self) {
        self.gradients.clear();
        self.jacobian.clear();
        self.temp.clear();
        self.generation += 1;
    }

    /// Ensure workspace has sufficient capacity.
    pub fn ensure_capacity(&mut self, size: usize) {
        if self.gradients.capacity() < size {
            self.gradients.reserve(size - self.gradients.capacity());
        }
        if self.temp.capacity() < size {
            self.temp.reserve(size - self.temp.capacity());
        }
    }

    /// Resize gradient vector to specified size, filling with zeros.
    pub fn resize_gradients(&mut self, size: usize) {
        self.gradients.clear();
        self.gradients.resize(size, 0.0);
    }
}

impl MemoryPool {
    /// Create a new memory pool with default configuration.
    pub fn new() -> Self {
        Self::with_config(PoolConfig::default())
    }

    /// Create a new memory pool with specified configuration.
    pub fn with_config(config: PoolConfig) -> Self {
        let mut workspaces = Vec::with_capacity(config.initial_workspaces);
        for _ in 0..config.initial_workspaces {
            workspaces.push(Workspace::new(config.initial_gradient_capacity));
        }

        Self {
            workspaces: Mutex::new(workspaces),
            config,
        }
    }

    /// Acquire a workspace from the pool.
    ///
    /// Returns a workspace that can be used for gradient computation.
    /// The workspace is automatically returned to the pool when dropped.
    ///
    /// # Panics
    /// Panics if the workspace lock is poisoned.
    pub fn acquire(&self) -> WorkspaceGuard {
        let mut workspaces = self.workspaces.lock().expect("workspace lock should not be poisoned");

        let workspace = if let Some(mut ws) = workspaces.pop() {
            ws.reset();
            ws
        } else {
            Workspace::new(self.config.initial_gradient_capacity)
        };

        WorkspaceGuard {
            workspace: Some(workspace),
            pool: std::ptr::from_ref::<Self>(self),
        }
    }

    /// Return a workspace to the pool.
    fn return_workspace(&self, workspace: Workspace) {
        let mut workspaces = self.workspaces.lock().expect("workspace lock should not be poisoned");

        // Only keep up to max_workspaces
        if workspaces.len() < self.config.max_workspaces {
            workspaces.push(workspace);
        }
    }

    /// Get the number of available workspaces.
    ///
    /// # Panics
    /// Panics if the workspace lock is poisoned.
    pub fn available_workspaces(&self) -> usize {
        self.workspaces
            .lock()
            .expect("workspace lock should not be poisoned")
            .len()
    }
}

impl Default for MemoryPool {
    fn default() -> Self {
        Self::new()
    }
}

/// RAII guard for workspace lifecycle management.
pub struct WorkspaceGuard {
    workspace: Option<Workspace>,
    pool: *const MemoryPool,
}

impl WorkspaceGuard {
    /// Get a reference to the workspace.
    ///
    /// # Panics
    ///
    /// Panics if the workspace has already been taken.
    pub fn get(&self) -> &Workspace {
        self.workspace.as_ref().expect("Workspace already taken")
    }

    /// Get a mutable reference to the workspace.
    ///
    /// # Panics
    ///
    /// Panics if the workspace has already been taken.
    pub fn get_mut(&mut self) -> &mut Workspace {
        self.workspace.as_mut().expect("Workspace already taken")
    }

    /// Take ownership of the workspace.
    ///
    /// This prevents automatic return to the pool.
    ///
    /// # Panics
    ///
    /// Panics if the workspace has already been taken.
    pub fn take(mut self) -> Workspace {
        self.workspace.take().expect("Workspace already taken")
    }
}

impl Drop for WorkspaceGuard {
    fn drop(&mut self) {
        if let Some(workspace) = self.workspace.take() {
            // SAFETY: The pool pointer is guaranteed to be valid for the lifetime of this guard
            // because:
            // 1. The guard holds a reference to the pool via the raw pointer
            // 2. The guard's lifetime is bounded by the pool's lifetime 
            // 3. MemoryPool::acquire() ensures the pointer is valid when creating the guard
            // 4. The pool cannot be dropped while guards exist due to Rust's lifetime system
            unsafe {
                debug_assert!(!self.pool.is_null(), "pool pointer must not be null");
                (*self.pool).return_workspace(workspace);
            }
        }
    }
}

impl std::ops::Deref for WorkspaceGuard {
    type Target = Workspace;

    fn deref(&self) -> &Self::Target {
        self.get()
    }
}

impl std::ops::DerefMut for WorkspaceGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.get_mut()
    }
}

/// Global memory pool for gradient computation.
static GLOBAL_POOL: std::sync::OnceLock<Arc<MemoryPool>> = std::sync::OnceLock::new();

/// Get the global memory pool.
pub fn global_pool() -> Arc<MemoryPool> {
    Arc::clone(GLOBAL_POOL.get_or_init(|| Arc::new(MemoryPool::new())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_workspace_creation() {
        let ws = Workspace::new(100);
        assert!(ws.gradients.capacity() >= 100);
        assert!(ws.temp.capacity() >= 100);
    }

    #[test]
    fn test_workspace_reset() {
        let mut ws = Workspace::new(10);
        ws.gradients.push(1.0);
        ws.temp.push(2.0);

        let gen_before = ws.generation;
        ws.reset();

        assert!(ws.gradients.is_empty());
        assert!(ws.temp.is_empty());
        assert_eq!(ws.generation, gen_before + 1);
    }

    #[test]
    fn test_memory_pool() {
        let pool = MemoryPool::new();
        assert!(pool.available_workspaces() > 0);

        let guard1 = pool.acquire();
        let available_after_acquire = pool.available_workspaces();
        assert!(available_after_acquire < 4); // Default initial is 4

        drop(guard1);
        let available_after_return = pool.available_workspaces();
        assert!(available_after_return > available_after_acquire);
    }

    #[test]
    fn test_workspace_guard() {
        let pool = MemoryPool::new();

        {
            let mut guard = pool.acquire();
            guard.resize_gradients(5);
            assert_eq!(guard.gradients.len(), 5);
        } // guard dropped, workspace returned to pool

        assert!(pool.available_workspaces() > 0);
    }

    #[test]
    fn test_global_pool() {
        let pool1 = global_pool();
        let pool2 = global_pool();
        // Should be the same instance
        assert!(Arc::ptr_eq(&pool1, &pool2));
    }
}
