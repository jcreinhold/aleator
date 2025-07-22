//! Analyze folded stack profiling data to identify bottlenecks
//!
//! Usage: analyze_profile <folded_stack_file>

#![allow(clippy::doc_markdown)]

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, BufReader};

#[derive(Debug, Default)]
struct ProfileStats {
    /// Total samples across all stacks
    total_samples: u64,
    /// Samples per function (exclusive - only when function is at top of stack)
    exclusive_samples: HashMap<String, u64>,
    /// Samples per function (inclusive - anywhere in stack)
    inclusive_samples: HashMap<String, u64>,
    /// Stack depth statistics
    max_depth: usize,
    avg_depth: f64,
}

fn parse_folded_stacks(path: &str) -> io::Result<ProfileStats> {
    let file = fs::File::open(path)?;
    let reader = BufReader::new(file);
    let mut stats = ProfileStats::default();
    let mut total_depth = 0;
    let mut stack_count = 0;

    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }

        // Split line into stack and count
        let parts: Vec<&str> = line.rsplitn(2, ' ').collect();
        if parts.len() != 2 {
            continue;
        }

        let count: u64 = match parts[0].parse() {
            Ok(n) => n,
            Err(_) => continue,
        };

        let stack = parts[1];
        let frames: Vec<&str> = stack.split(';').collect();

        // Update statistics
        stats.total_samples += count;
        stack_count += 1;
        total_depth += frames.len();
        stats.max_depth = stats.max_depth.max(frames.len());

        // Count exclusive samples (top of stack)
        if let Some(top_frame) = frames.last() {
            if !top_frame.is_empty() {
                *stats.exclusive_samples.entry((*top_frame).to_string()).or_insert(0) += count;
            }
        }

        // Count inclusive samples (anywhere in stack)
        for frame in &frames {
            if !frame.is_empty() {
                *stats.inclusive_samples.entry((*frame).to_string()).or_insert(0) += count;
            }
        }
    }

    stats.avg_depth = if stack_count > 0 {
        total_depth as f64 / f64::from(stack_count)
    } else {
        0.0
    };

    Ok(stats)
}

fn print_top_functions(samples: &HashMap<String, u64>, total: u64, title: &str, limit: usize) {
    println!("\n{}", "=".repeat(60));
    println!("{title}");
    println!("{}", "=".repeat(60));
    println!("{:<50} {:>10} {:>7}", "Function", "Samples", "Percent");
    println!("{}", "-".repeat(60));

    let mut sorted: Vec<_> = samples.iter().collect();
    sorted.sort_by(|a, b| b.1.cmp(a.1));

    for (func, count) in sorted.iter().take(limit) {
        let percent = (**count as f64 / total as f64) * 100.0;
        // Truncate long function names
        let display_name = if func.len() > 48 {
            format!("{}...", &func[..45])
        } else {
            (*func).to_string()
        };
        println!("{display_name:<50} {count:>10} {percent:>6.1}%");
    }
}

fn identify_aleator_hotspots(stats: &ProfileStats) {
    println!("\n{}", "=".repeat(60));
    println!("Aleator-Specific Hotspots");
    println!("{}", "=".repeat(60));

    // Look for specific Aleator patterns
    let patterns = [
        ("Distribution::sample", "Distribution sampling"),
        ("Distribution::log_prob", "Log probability computation"),
        ("MetropolisHastings", "MCMC sampling"),
        ("Context::sample", "Context sampling"),
        ("Context::observe", "Context observation"),
        ("ExecutionTrace", "Trace operations"),
        ("transform", "Parameter transforms"),
        ("format!", "String formatting (addresses)"),
        ("HashMap", "HashMap operations"),
        ("Backend", "Backend operations"),
    ];

    for (pattern, description) in &patterns {
        let mut total_exclusive = 0u64;
        let mut total_inclusive = 0u64;
        let mut matching_funcs = Vec::new();

        for (func, &count) in &stats.inclusive_samples {
            if func.contains(pattern) {
                total_inclusive += count;
                matching_funcs.push((func.clone(), count));
            }
        }

        for (func, &count) in &stats.exclusive_samples {
            if func.contains(pattern) {
                total_exclusive += count;
            }
        }

        if total_inclusive > 0 {
            let inclusive_pct = (total_inclusive as f64 / stats.total_samples as f64) * 100.0;
            let exclusive_pct = (total_exclusive as f64 / stats.total_samples as f64) * 100.0;

            println!("\n{description}: ");
            println!("  Inclusive: {inclusive_pct:.1}% ({total_inclusive} samples)");
            println!("  Exclusive: {exclusive_pct:.1}% ({total_exclusive} samples)");

            // Show top 3 specific functions
            matching_funcs.sort_by(|a, b| b.1.cmp(&a.1));
            for (func, count) in matching_funcs.iter().take(3) {
                let pct = (*count as f64 / stats.total_samples as f64) * 100.0;
                println!("    - {func}: {pct:.1}%");
            }
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 2 {
        eprintln!("Usage: {} <folded_stack_file>", args[0]);
        eprintln!("Example: {} profiling_results/stacks.folded", args[0]);
        std::process::exit(1);
    }

    let path = &args[1];

    match parse_folded_stacks(path) {
        Ok(stats) => {
            println!("Profile Analysis Report");
            println!("======================");
            println!("Total samples: {}", stats.total_samples);
            println!("Unique functions: {}", stats.inclusive_samples.len());
            println!("Max stack depth: {}", stats.max_depth);
            println!("Avg stack depth: {:.1}", stats.avg_depth);

            // Top exclusive (self time)
            print_top_functions(
                &stats.exclusive_samples,
                stats.total_samples,
                "Top 20 Functions by Exclusive Time (Self)",
                20,
            );

            // Top inclusive (total time)
            print_top_functions(
                &stats.inclusive_samples,
                stats.total_samples,
                "Top 20 Functions by Inclusive Time (Total)",
                20,
            );

            // Aleator-specific analysis
            identify_aleator_hotspots(&stats);
        }
        Err(e) => {
            eprintln!("Error reading profile data: {e}");
            std::process::exit(1);
        }
    }
}
