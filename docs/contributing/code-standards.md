# Design Philosophy Principles

## Code Architecture (Rich Hickey - "Simple Made Easy")

- **Distinguish simple from easy**: Simple = one concern, not intertwined; Easy = familiar, convenient
- **Prioritize simplicity over easiness**: Choose designs that reduce conceptual complexity
- **Avoid complecting**: Don't braid together different concerns in single components
- **Prefer composition over inheritance**: Build complex behavior from simple, composable parts
- **Use immutable data structures** when possible to eliminate state complexity
- **Separate data, functions, and namespaces** clearly for better modularity

## Module Design (Ousterhout - "A Philosophy of Software Design")

- **Create deep modules**: Simple interfaces hiding powerful, well-encapsulated functionality
- **Minimize cognitive load**: Design interfaces that don't overwhelm users with complexity
- **Optimize for common cases**: Make frequent operations simple and clear
- **Avoid shallow modules**: Don't create complex interfaces for minimal functionality
- **Use information hiding**: Abstract away implementation details effectively
- **Choose clear, consistent names** that reveal intent throughout the codebase

## Documentation Philosophy (Orwell - "Politics and the English Language")

_Documentation should explain **why** the code works this way (design rationale), not **how** it works (implementation details):_

- **Use concrete, specific language**: Explain actual design decisions, not abstract concepts
- **Choose simple, clear words**: Avoid technical jargon when simpler terms suffice
- **Cut unnecessary words**: Be concise in explaining design rationale
- **Use active voice**: "We chose X because Y" rather than "X was chosen"
- **Avoid documentation jargon**: Explain design choices in plain language
- **Be precise about reasoning**: Clearly state why alternative approaches were rejected

## Technical Implementation Standards

Apply expert-level knowledge in performance engineering, statistics/algorithms, and Rust systems programming:

- **Idiomatic Rust**: Follow language conventions and best practices
- **Mathematical correctness**: Implement algorithms with verified statistical properties
- **Performance-conscious**: Profile and optimize critical paths
- **Design-focused documentation**: Explain architectural decisions and trade-offs made
- **Instrumented for observability**: Include tracing for debugging and verification
- **Repository compliance**: Follow all conventions specified in `docs/contributing/clippy.md`

## Documentation Guidelines

Good documentation answers:

- _Why_ was this approach chosen over alternatives?
- _What_ design constraints influenced this implementation?
- _When_ should users prefer this component over others?
- _What_ trade-offs were made and why?

Avoid documenting _how_ the code works—the code itself should be self-explanatory.
