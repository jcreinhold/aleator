# Rust Bad Practices Reference

## Panic-Inducing Methods

### `unwrap()`

**Problem:** Crashes program on `None` or `Err`

```rust
// BAD
let contents = std::fs::read_to_string("config.txt").unwrap();
```

**Alternative:** Use pattern matching or `?` operator

```rust
// GOOD
match std::fs::read_to_string("config.txt") {
    Ok(contents) => process_config(contents),
    Err(e) => handle_error(e),
}
```

### `expect()`

**Problem:** Still panics, just with custom message

```rust
// BAD
let value = some_result.expect("This should never fail");
```

**Alternative:** Proper error handling or use only in debug builds

```rust
// GOOD
#[cfg(debug_assertions)]
let value = some_result.expect("Debug: operation failed");
#[cfg(not(debug_assertions))]
let value = some_result.unwrap_or_default();
```

### Array Indexing `[]`

**Problem:** Panics on out-of-bounds access

```rust
// BAD
let item = vec[index];
```

**Alternative:** Use safe bounds checking

```rust
// GOOD
if let Some(item) = vec.get(index) {
    process_item(item);
}
```

### `todo!()` and `unimplemented!()`

**Problem:** Placeholder macros that panic when executed

```rust
// BAD
fn complex_algorithm() -> Result<Vec<i32>, Error> {
    todo!("Implement sorting algorithm")
}
```

**Alternative:** Return proper errors

```rust
// GOOD
fn complex_algorithm() -> Result<Vec<i32>, Error> {
    Err(Error::NotImplemented("Complex algorithm not yet available"))
}
```

### `unreachable!()`

**Problem:** Panics if assumptions change

```rust
// BAD
match status {
    Status::Active => handle_active(),
    Status::Inactive => handle_inactive(),
    _ => unreachable!("No other variants exist"),
}
```

**Alternative:** Handle unexpected cases gracefully

```rust
// GOOD
match status {
    Status::Active => handle_active(),
    Status::Inactive => handle_inactive(),
    other => {
        log::error!("Unexpected status: {:?}", other);
        Err(AppError::UnexpectedState)
    }
}
```

### `panic!()`

**Problem:** Directly terminates program

```rust
// BAD
if critical_condition {
    panic!("Critical error occurred!");
}
```

**Alternative:** Return errors for proper handling

```rust
// GOOD
if critical_condition {
    return Err(AppError::CriticalCondition);
}
```

## Unsafe Operations

### `get_unchecked()`

**Problem:** No bounds checking, undefined behavior on invalid index

```rust
// BAD
let item = unsafe { vec.get_unchecked(index) };
```

**Alternative:** Safe bounds checking or documented safety

```rust
// GOOD
let item = vec.get(index).ok_or(AppError::IndexOutOfBounds)?;

// ACCEPTABLE with safety documentation
/// SAFETY: Caller must ensure index < vec.len()
unsafe fn get_unchecked_safe(vec: &[T], index: usize) -> &T {
    debug_assert!(index < vec.len());
    vec.get_unchecked(index)
}
```

### `transmute()`

**Problem:** Unsafe memory reinterpretation

```rust
// BAD
let bytes: [u8; 4] = unsafe { std::mem::transmute(value) };
```

**Alternative:** Safe conversion methods

```rust
// GOOD
let bytes = value.to_le_bytes();
```

### Undocumented `unsafe` blocks

**Problem:** Using `unsafe` without explaining safety invariants

```rust
// BAD
unsafe {
    let ptr = data.as_ptr().add(index);
    *ptr = new_value;
}
```

**Alternative:** Document safety requirements

```rust
// GOOD
/// SAFETY: Caller must ensure index < data.len()
unsafe fn update_unchecked(data: &mut [i32], index: usize, value: i32) {
    debug_assert!(index < data.len());
    *data.get_unchecked_mut(index) = value;
}
```

## Memory Safety Issues

### `std::mem::forget()`

**Problem:** Prevents destructors from running, causes memory leaks

```rust
// BAD
std::mem::forget(expensive_resource);
```

**Alternative:** Use RAII or explicit resource management

```rust
// GOOD
{
    let _resource = ExpensiveResource::new();
    // Automatically cleaned up
}
```

### Creating Dangling References

**Problem:** References that outlive their data

```rust
// BAD
let ptr = {
    let data = vec![1, 2, 3];
    data.as_ptr() // data dropped, ptr is dangling
};
```

**Alternative:** Return owned data or use proper lifetimes

```rust
// GOOD
fn get_data() -> Vec<i32> {
    vec![1, 2, 3] // Return owned data
}
```

## Concurrency Issues

### Mutex Deadlocks

**Problem:** Acquiring multiple locks in different orders

```rust
// BAD
let _guard1 = data1.lock().unwrap();
let _guard2 = data2.lock().unwrap(); // Can deadlock if another thread locks in reverse order
```

**Alternative:** Consistent lock ordering or try_lock

```rust
// GOOD
let _guard1 = data1.lock().unwrap();
let _guard2 = data2.lock().unwrap(); // Always acquire in same order

// OR
let _guard1 = data1.try_lock().ok_or(Error::WouldBlock)?;
let _guard2 = data2.try_lock().ok_or(Error::WouldBlock)?;
```

### Blocking in Async Context

**Problem:** Using blocking operations in async functions

```rust
// BAD
async fn bad_async() -> Result<String, Error> {
    let result = std::fs::read_to_string("file.txt")?; // Blocks!
    Ok(result)
}
```

**Alternative:** Use async equivalents

```rust
// GOOD
async fn good_async() -> Result<String, Error> {
    let result = tokio::fs::read_to_string("file.txt").await?;
    Ok(result)
}
```

### Unprotected Shared Mutable State

**Problem:** Sharing mutable data across threads without synchronization

```rust
// BAD
static mut COUNTER: i32 = 0;

fn increment() {
    unsafe { COUNTER += 1; } // Data race!
}
```

**Alternative:** Use atomic types or proper synchronization

```rust
// GOOD
use std::sync::atomic::{AtomicI32, Ordering};
static COUNTER: AtomicI32 = AtomicI32::new(0);

fn increment() {
    COUNTER.fetch_add(1, Ordering::SeqCst);
}
```

## Error Handling Issues

### Swallowing Errors

**Problem:** Converting errors to None or losing error information

```rust
// BAD
fn risky_operation() -> Option<String> {
    match std::fs::read_to_string("config.txt") {
        Ok(content) => Some(content),
        Err(_) => None, // Lost error information!
    }
}
```

**Alternative:** Preserve error information

```rust
// GOOD
fn good_operation() -> Result<String, std::io::Error> {
    std::fs::read_to_string("config.txt")
}
```

## Performance Anti-Patterns

### Unnecessary String Allocations

**Problem:** Creating heap allocations in hot paths

```rust
// BAD
fn process_lines(text: &str) -> Vec<String> {
    text.lines()
        .map(|line| line.to_string()) // Unnecessary allocation
        .collect()
}
```

**Alternative:** Work with borrowed data

```rust
// GOOD
fn process_lines(text: &str) -> Vec<&str> {
    text.lines()
        .filter(|line| !line.is_empty())
        .collect()
}
```

### Inefficient String Concatenation

**Problem:** Using `+` operator in loops

```rust
// BAD
let mut result = String::new();
for item in items {
    result = result + item; // Creates new string each time
}
```

**Alternative:** Use `push_str` or pre-allocate capacity

```rust
// GOOD
let mut result = String::new();
for item in items {
    result.push_str(item);
}

// BETTER
let capacity = items.iter().map(|s| s.len()).sum();
let mut result = String::with_capacity(capacity);
```

## Security Vulnerabilities

### Unsafe Deserialization

**Problem:** Deserializing untrusted data without validation

```rust
// BAD
let config: UserConfig = serde_json::from_str(untrusted_json)?;
```

**Alternative:** Validate after deserialization

```rust
// GOOD
let config: UserConfig = serde_json::from_str(untrusted_json)?;
config.validate()?;
```

### Path Traversal

**Problem:** Using user input directly in file paths

```rust
// BAD
let path = format!("static/{}", user_filename); // Vulnerable to ../../../etc/passwd
```

**Alternative:** Validate and sanitize paths

```rust
// GOOD
if user_filename.contains("..") || user_filename.contains('/') {
    return Err(Error::InvalidPath);
}
let path = Path::new("static").join(user_filename);
```

### Command Injection

**Problem:** Using user input in shell commands

```rust
// BAD
let command = format!("tar -czf backup.tar.gz {}", user_input);
std::process::Command::new("sh").arg("-c").arg(&command).status()?;
```

**Alternative:** Use proper argument passing

```rust
// GOOD
std::process::Command::new("tar")
    .arg("-czf")
    .arg("backup.tar.gz")
    .arg(&validated_user_input)
    .status()?;
```

## API Design Issues

### Exposing Internal Details

**Problem:** Public fields that reveal implementation

```rust
// BAD
pub struct Database {
    pub connection: rusqlite::Connection, // Internal detail exposed
}
```

**Alternative:** Hide implementation behind methods

```rust
// GOOD
pub struct Database {
    connection: rusqlite::Connection, // Private
}

impl Database {
    pub fn query(&self, sql: &str) -> Result<Vec<Row>, Error> {
        // Controlled access to internal connection
    }
}
```

### Inconsistent Error Handling

**Problem:** Different methods returning different error types

```rust
// BAD
impl Service {
    pub fn get_user(&self, id: u32) -> Option<User> { /* ... */ }
    pub fn create_user(&self, user: User) -> Result<(), String> { /* ... */ }
    pub fn delete_user(&self, id: u32) -> bool { /* ... */ }
}
```

**Alternative:** Consistent error types across API

```rust
// GOOD
impl Service {
    pub fn get_user(&self, id: u32) -> Result<User, ServiceError> { /* ... */ }
    pub fn create_user(&self, user: User) -> Result<(), ServiceError> { /* ... */ }
    pub fn delete_user(&self, id: u32) -> Result<User, ServiceError> { /* ... */ }
}
```
