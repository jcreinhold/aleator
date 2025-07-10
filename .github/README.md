# GitHub Actions CI/CD Documentation

This directory contains GitHub Actions workflows for automated testing, linting, building, and deployment of the Aleator probabilistic programming library.

## Workflows Overview

### 🔄 `ci.yml` - Continuous Integration

**Triggers:** Push to `main`/`develop`, Pull Requests

**Jobs:**

- **Test Suite**: Multi-platform testing (Ubuntu, Windows, macOS) across Rust versions (stable, beta, nightly)
- **Code Coverage**: Generates coverage reports using `cargo-llvm-cov` and uploads to Codecov
- **Performance Benchmarks**: Runs Criterion benchmarks on PRs with performance regression detection
- **Security Audit**: Uses `cargo-audit` and `cargo-deny` to check for security vulnerabilities and license compliance
- **Documentation**: Builds and deploys documentation to GitHub Pages
- **Examples**: Validates all tutorial examples run successfully
- **MSRV**: Tests against Minimum Supported Rust Version (1.70)
- **Cross-compilation**: Tests builds for multiple targets including WASM
- **Additional Linting**: Pedantic Clippy lints and Miri for unsafe code validation
- **Spell Check**: Uses `typos` to catch spelling errors in documentation
- **Dependency Review**: Reviews new dependencies in PRs

**Features:**

- ✅ Comprehensive Rust toolchain testing
- ✅ Multi-platform compatibility verification
- ✅ Automated documentation deployment
- ✅ Performance regression detection
- ✅ Security vulnerability scanning
- ✅ Spell checking for documentation
- ✅ WASM compatibility testing

### 🚀 `release.yml` - Release Automation

**Triggers:** Git tags matching `v*` pattern

**Jobs:**

- **Create Release**: Generates GitHub release with changelog
- **Build and Upload**: Cross-compiles binaries for multiple platforms and uploads as release assets
- **Publish Crate**: Publishes to crates.io with version verification
- **Update Documentation**: Deploys latest documentation

**Supported Platforms:**

- Linux (GNU and musl)
- Windows (MSVC)
- macOS (Intel and Apple Silicon)

### 🌙 `nightly.yml` - Nightly Development Builds

**Triggers:** Daily at 2 AM UTC, Manual dispatch

**Jobs:**

- **Nightly Testing**: Tests with latest Rust nightly features
- **Performance Tracking**: Long-term performance monitoring
- **Dependency Audit**: Daily security and dependency health checks
- **Coverage Tracking**: Comprehensive coverage analysis
- **Ecosystem Integration**: Tests compatibility with popular Rust crates
- **Cleanup**: Maintains workflow artifact hygiene

**Automated Issue Creation:**

- Creates issues for outdated dependencies
- Notifies maintainers of nightly build failures

### 🔧 `dependabot.yml` - Dependency Management

**Features:**

- Weekly dependency updates
- Grouped patch updates to reduce PR noise
- Auto-merge for passing patch updates
- Separate handling for Cargo and GitHub Actions dependencies

## Configuration Files

### `deny.toml` - Cargo Deny Configuration

Defines security and licensing policies:

- **Allowed Licenses**: MIT, Apache-2.0, BSD variants
- **Denied Licenses**: GPL family, AGPL
- **Advisory Database**: RustSec security advisories
- **Multiple Versions**: Warnings for dependency duplication

### `.typos.toml` - Spell Checker Configuration

Project-specific dictionary including:

- Rust keywords and standard types
- Probabilistic programming terminology
- Technical abbreviations (MCMC, API, etc.)

## Secrets Required

For full functionality, configure these repository secrets:

| Secret                 | Purpose              | Required For     |
| ---------------------- | -------------------- | ---------------- |
| `CODECOV_TOKEN`        | Coverage reporting   | CI workflow      |
| `CARGO_REGISTRY_TOKEN` | crates.io publishing | Release workflow |

## Branch Protection Rules

Recommended branch protection settings for `main`:

```yaml
required_status_checks:
  strict: true
  contexts:
    - "CI Success"
    - "Test Suite (ubuntu-latest, stable)"
    - "Test Suite (windows-latest, stable)"
    - "Test Suite (macos-latest, stable)"
    - "Code Coverage"
    - "Security Audit"
    - "Documentation"

enforce_admins: true
required_pull_request_reviews:
  required_approving_review_count: 1
  dismiss_stale_reviews: true
restrictions: null
```

## Performance Monitoring

The CI system includes several performance monitoring features:

1. **Benchmark Regression Detection**: Criterion benchmarks run on every PR with automatic alerts for >200% performance regressions
2. **Nightly Performance Tracking**: Long-term performance trends stored in `gh-pages` branch
3. **Coverage Tracking**: Code coverage trends over time with Codecov integration

## Local Development Integration

### Pre-commit Hooks

Run locally before pushing:

```bash
# Format code
cargo fmt --all

# Run clippy with project settings
cargo clippy --all-targets --all-features -- -D warnings

# Run tests
cargo test --all-features

# Run security audit
cargo audit

# Check spelling
typos
```

### Benchmark Locally

```bash
cargo bench --all-features
```

### Coverage Locally

```bash
cargo install cargo-llvm-cov
cargo llvm-cov --all-features --html
open target/llvm-cov/html/index.html
```

## Troubleshooting

### Common CI Failures

1. **Clippy Failures**: Usually indicate code quality issues. Run `cargo clippy --fix` locally
2. **Format Failures**: Run `cargo fmt --all` locally
3. **Test Failures**: Investigate specific test failures in CI logs
4. **Coverage Drops**: May indicate insufficient test coverage for new code
5. **Security Audits**: Check `cargo audit` output for vulnerable dependencies

### Workflow Debugging

- Use `workflow_dispatch` triggers for manual testing
- Check individual job logs for detailed error information
- Use `continue-on-error: true` for non-critical jobs during debugging

### Performance Regression Investigation

1. Check benchmark comparison in PR comments
2. Review Criterion HTML reports in CI artifacts
3. Compare against nightly performance trends
4. Use `cargo bench` locally to reproduce issues

## Best Practices

### For Contributors

1. **Test Locally**: Run the full test suite before pushing
2. **Write Tests**: Maintain or improve test coverage
3. **Document Changes**: Update documentation for public API changes
4. **Performance**: Consider performance implications of changes
5. **Security**: Be mindful of dependency additions and unsafe code

### For Maintainers

1. **Monitor Nightly Builds**: Address failures promptly
2. **Review Dependencies**: Regularly audit dependency updates
3. **Update MSRV**: Carefully consider MSRV bumps
4. **Documentation**: Keep documentation in sync with code changes
5. **Security**: Promptly address security advisories

## Future Enhancements

Potential improvements to the CI/CD pipeline:

- [ ] Integration with fuzzing tools (cargo-fuzz)
- [ ] Property-based testing with proptest
- [ ] Memory usage monitoring
- [ ] Integration testing with real-world probabilistic models
- [ ] Performance comparison against other PPL implementations
- [ ] Automated API documentation generation
- [ ] Integration with scientific computing benchmarks

## Resources

- [GitHub Actions Documentation](https://docs.github.com/en/actions)
- [Rust CI Best Practices](https://github.com/actions-rs)
- [Cargo Documentation](https://doc.rust-lang.org/cargo/)
- [Clippy Lints](https://rust-lang.github.io/rust-clippy/)
- [Criterion Benchmarking](https://bheisler.github.io/criterion.rs/book/)
