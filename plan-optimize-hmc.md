Plan to Optimize HMC Performance by Removing String Operations from Hot Paths │
│ │Grii
│ Performance Issues Found: │
│ │
│ 1. Hot Path String Formatting (Critical): │
│ - Line 430 in sampler.rs: format!("{}", s.as_ref().address) == \*param_name - This occurs during parameter │
│ initialization for EVERY parameter │
│ - Line 336 in sampler.rs: divergence_type.description() - Calls format! in divergence tracking │
│ 2. Potential Memory Allocations in Hot Paths: │
│ - Multiple .collect() calls creating new vectors in the leapfrog integration loop │
│ - Clone operations on state during integration │
│ - Arc allocations for transforms during initialization │
│ 3. I/O Operations During Sampling: │
│ - eprintln! calls during divergence events (lines 331-337) and verbose logging (lines 365-370) │
│ - These can cause context switches and slow down the sampler │
│ │
│ Optimization Plan: │
│ │
│ 1. Replace String Formatting in Parameter Lookup: │
│ - Change the address comparison to avoid format! by implementing a proper comparison method │
│ - Consider caching parameter indices during initialization to avoid repeated lookups │
│ 2. Defer String Formatting for Divergences: │
│ - Store divergence information as enum variants instead of formatted strings │
│ - Only format when actually displaying to the user after sampling completes │
│ 3. Reduce Allocations in Leapfrog Integration: │
│ - Pre-allocate vectors for momentum and position updates │
│ - Use in-place operations where possible │
│ - Consider using a pool of reusable vectors │
│ 4. Buffer or Defer Logging: │
│ - Collect diagnostic messages in a buffer instead of immediate eprintln! │
│ - Output all diagnostics at once after sampling completes │
│ - Make verbose logging conditional on a cheaper flag check │
│ 5. Cache Transform Lookups: │
│ - Store transforms by index instead of repeatedly looking them up │
│ - Pre-compute transform indices during initialization │
│ │
│ These optimizations should significantly improve HMC performance by removing string operations and I/O from │
│ the critical sampling loops.
