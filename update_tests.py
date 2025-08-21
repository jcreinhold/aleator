#!/usr/bin/env python3
"""Update analytical_posterior_tests.rs to use new ConstrainedSamplingResults API."""

import re

# Read the file
with open('/Users/jcreinhold/Code/aleator/crates/aleator-nuts/tests/analytical_posterior_tests.rs', 'r') as f:
    content = f.read()

# Pattern to find test methods that need updating
pattern = re.compile(
    r'let mut sampler = NutsSampler::new\([^)]+\)[^;]+;\s*'
    r'let initial = ([^;]+);\s*'
    r'let results = sampler\s*\.run\(initial, (\d+), (\d+), &adapter\)',
    re.MULTILINE | re.DOTALL
)

def replace_func(match):
    initial = match.group(1)
    warmup = match.group(2)
    samples = match.group(3)
    return f'''let initial = {initial};

    let results = adapter
        .sample(initial, {warmup}, {samples}, config)'''

# Replace all occurrences
content = pattern.sub(replace_func, content)

# Also update .samples to .samples()
content = re.sub(r'results\.samples\.iter\(\)', 'results.samples().iter()', content)
content = re.sub(r'results\.samples\.len\(\)', 'results.num_samples()', content)
content = re.sub(r'results\.diagnostics\.', 'results.diagnostics().', content)
content = re.sub(r'results\.sample_info', 'results.sample_info()', content)

# Write back
with open('/Users/jcreinhold/Code/aleator/crates/aleator-nuts/tests/analytical_posterior_tests.rs', 'w') as f:
    f.write(content)

print("Updated test file")