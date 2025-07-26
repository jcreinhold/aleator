#!/bin/bash
set -e

echo "Testing tensor extraction..."

# 1. Run existing tests without tensor features
echo "Testing aleator-core without tensor dependencies..."
cd aleator-core
cargo test --no-default-features
cargo test

# 2. Test aleator-tensor separately
echo "Testing aleator-tensor crate..."
cd ../aleator-tensor
cargo test

# 3. Test main aleator crate without tensor
echo "Testing aleator without tensor feature..."
cd ../aleator
cargo test

# 4. Test main aleator crate with tensor
echo "Testing aleator with tensor feature..."
cargo test --features tensor

# 5. Check that core builds without burn
echo "Checking aleator-core has no burn dependencies..."
cd ../aleator-core
! cargo tree | grep -i burn || (echo "ERROR: aleator-core still depends on burn!" && exit 1)

echo "✓ All tests pass"
