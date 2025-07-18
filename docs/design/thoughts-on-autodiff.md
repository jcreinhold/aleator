The current problem is that parameter injection breaks the computational graph needed for autodiff to work.

Let me think through the fundamental issue:

1. The Problem:
   - Probabilistic programs in Aleator use a Context that samples from distributions
   - Parameter injection works by intercepting these samples and returning pre-determined values
   - However, when we store parameters in ParameterStore and retrieve them, we get clones
   - These clones, while maintaining gradient tracking in Burn, create a disconnected computational graph
   - The distributions then compute log_prob on these values, but the connection to the original tracked parameters is lost

2. Why This Happens: - The Context and Distribution abstractions were designed for sampling, not for maintaining computational graphs - The parameter injection was added later as a way to evaluate programs at specific points - But it wasn't designed with autodiff in mind

3. Potential Solutions:

Option A: Functional Transformation

- Transform probabilistic programs into pure functions from parameters to log probability
- This is what SimpleBurnGradient does - it takes a pure function
- But we need to automatically transform programs into such functions
- Challenge: How to handle the dynamic structure of programs?

Option B: Gradient-Aware Context - Modify Context to maintain gradient flow - Instead of storing and retrieving values, maintain references to tracked tensors - Challenge: Rust's ownership model makes this difficult

Option C: Trace-Based Differentiation - Record the program structure, then replay it with gradient-tracked parameters - Similar to what PyTorch's JIT does - Challenge: Need to capture all operations, not just sample sites

Option D: Distribution Registry with Lazy Evaluation - Instead of computing log_prob immediately, build a computational graph - Distributions return "lazy" log_prob computations that are evaluated later - Challenge: Requires significant changes to the distribution trait

Option E: Two-Phase Execution - First phase: Discover structure (current approach) - Second phase: Build a single computational graph with all operations - This is similar to Option C but more explicit

I'm exploring approaches that maintain computational simplicity while solving the gradient tracking challenge. The key
is finding a solution that doesn't introduce unnecessary complexity to the system's design. Lazy evaluation and tracing
seem promising, as they allow for a more flexible approach to maintaining the computational graph.

The core challenge remains creating a seamless integration between probabilistic sampling and gradient-based
optimization. Each option presents trade-offs between implementation complexity and system flexibility.

The current system intertwines sampling with gradient computation, which violates principles of clean software design.
A pure functional approach offers a more elegant solution by separating concerns and providing a clear bridge between
sampling and gradient tracking.

The proposed strategy involves:

1. Preserving the existing sampling mechanism
2. Creating a separate gradient computation system
3. Developing a conversion mechanism for pure function evaluation

This approach aligns with principles of simplicity, ensuring each component has a single, well-defined responsibility
while maintaining the system's overall modularity and extensibility.

The core challenge lies in the fundamental disconnect between distribution representations and backend scalar types,
which disrupts gradient flow. By making distributions truly generic and adapting the context's distribution trait to
work directly with backend scalars, we can create a more robust and flexible gradient computation system.

The conversion between f64 and backend scalars at the distribution boundary introduces critical limitations.
Specifically, the current implementation forces unnecessary type transformations that break computational graph
tracking.

The solution requires carefully redesigning how distributions interact with different computational backends, ensuring
seamless scalar type handling and maintaining gradient continuity throughout sampling and probability calculations.

By leveraging the existing generic backend support in aleator_core's Normal distribution, we can eliminate intermediate
conversions and preserve the computational graph's integrity.

The core problem stems from factory functions that rigidly create SimpleBackend distributions, causing backend
mismatches when working across different computational contexts. This limits flexibility and disrupts gradient flow.

Three potential strategies emerge: generalize factory functions to support multiple backends, develop backend-specific
constructors, or implement intelligent distribution conversion mechanisms within the context layer. Each approach aims
to seamlessly bridge computational backends while maintaining type-level guarantees.

The solution requires careful design to ensure that distribution creation remains flexible yet type-safe, preventing
unintended scalar conversions that break automatic differentiation pipelines.

The most promising approach involves directly reconstructing computational graphs using backend-specific operations,
bypassing generic distribution traits. By recording program structure and parameters, we can dynamically rebuild
computations that preserve gradient information across different computational backends.

This strategy demands enhancing metadata structures like DistributionInfo to capture precise parameter details,
enabling precise graph reconstruction and maintaining computational integrity during backend transitions.

The core solution prioritizes simplicity: requiring pure functional programming paradigms, providing supportive helper
utilities, and avoiding complex automatic conversion mechanisms. This approach ensures clean, performant gradient
computation while minimizing system complexity.

The key is creating a flexible yet straightforward mechanism that supports autodifferentiation without introducing
excessive architectural overhead, focusing on direct parameter tracking and computational graph reconstruction.

From a software design perspective, the strategy emphasizes critical principles: hiding implementation details,
creating modular components with clear interfaces, and developing uniform solutions that work consistently across
different program structures. The goal is a gradient computation system that remains elegant, performant, and minimally
invasive to existing code patterns.

The proposed method centers on establishing a separate, optimized gradient computation path that coexists with the
current sampling infrastructure, providing a clean separation of concerns while maintaining system flexibility.

The key challenge involves bridging context-based programs with pure functional approaches. By focusing on enhancing
DistributionInfo to store actual parameters and ensuring distributions capture their parameters during creation, we can
create a more robust tracing mechanism for gradient computation.

The implementation requires careful modification of distribution factory functions and introducing a method to extract
distribution parameters systematically, enabling more precise computational reconstruction.

However, the most elegant solution emerges from simplifying the approach: implementing log probability functions
directly for HMC with autodiff, maintaining a clear separation between sampling and gradient computation contexts. This
strategy preserves system integrity while providing flexibility for users who prefer pure functional implementations
or finite difference methods.

The key breakthrough involves creating gradient-aware distributions that work seamlessly with BurnScalar, enabling
type-safe computation without modifying existing distribution implementations. By designing parallel distribution types
specifically for gradient computation, we can achieve a clean architectural separation that prevents accidental
backend mixing.

This approach prioritizes modularity and extensibility, allowing users to choose between sampling-focused and
gradient-computation distributions based on their specific requirements. The design maintains a principled separation
of concerns while providing a straightforward mechanism for advanced probabilistic programming techniques.

The minimal implementation involves creating backend-specific factory functions that generate distributions compatible
with different computational contexts. This strategy ensures smooth integration without extensive refactoring, focusing
on the precise points where backend conversion occurs.

Tracing the sampling workflow reveals the core challenge: converting between backend types while preserving gradient
information. By introducing targeted distribution variants that natively support the desired computational backend, we
can resolve the gradient flow interruption with minimal architectural disruption.

The key insight emerges from recognizing that intelligent context conversion could dynamically rebuild distributions to
match the current computational environment. This approach maintains flexibility without forcing users to modify their
existing code structure.

Exploring alternative design strategies suggests creating a specialized context for autodifferentiation might introduce
unnecessary complexity. The goal remains finding an elegant, straightforward solution that minimizes architectural
overhead while solving the fundamental backend compatibility challenge.

A pragmatic method involves directly embedding parameter extraction logic within distribution information retrieval. By
implementing targeted parameter capture mechanisms, we can reconstruct computational representations without extensive
framework modifications.

The proposed strategy centers on developing a mechanism to extract distribution parameters programmatically,
potentially through carefully designed getter methods or introspective techniques that preserve the original
computational intent while enabling seamless backend transitions.

The core challenge lies in accessing internal distribution parameters without disrupting existing architectural
constraints, requiring a nuanced approach that balances implementation simplicity with robust parameter extraction
capabilities.

I see a potential strategy emerging: modifying the dist_info() method to convert distribution parameters into storable
f64 values. By leveraging the existing method and transforming backend-specific parameters into a universal
representation, we could capture essential distribution characteristics without extensive refactoring.

The conversion process would involve carefully extracting mean and standard deviation, ensuring compatibility across
different computational backends while maintaining the minimal invasiveness of the proposed solution.

This approach suggests a pragmatic interim solution: implementing targeted parameter extraction for standard
distributions, with a clear pathway to more robust, generalized parameter handling in future iterations of the library.

I'll explore a method to reverse-engineer distribution parameters by strategically evaluating probability density at
specific points. By leveraging mathematical properties of known distributions like Normal(μ, σ), we can derive mean and
standard deviation through clever log-probability calculations.

The core strategy involves creating targeted extraction logic for common distribution types, accepting that this is a
temporary workaround until a more elegant, comprehensive solution can be developed in the core library.

Considering the user's core requirements, I see a path forward that maintains system modularity while enabling
autodifferentiation. The approach involves creating an abstraction layer that allows seamless gradient computation
without disrupting existing architectural patterns.

A promising direction emerges: developing an AutodiffProgram trait that decouples gradient computation from
distribution representation. By implementing this trait for closures and integrating with SimpleBurnGradient, we can
achieve a clean, flexible system that supports performant autodifferentiation with minimal code modifications.

The key is creating an interface that transforms probabilistic computations into pure, differentiable functions while
preserving the underlying system's flexibility and extensibility.

Exploring alternative strategies, I recognize the potential of modifying distribution representations to expose
parameters more directly. This could involve restructuring sampling methods to enable easier parameter extraction,
potentially simplifying gradient computation without extensive refactoring.

The most pragmatic solution likely involves minimal changes: adding parameter getters to distributions, leveraging
these to populate gradient information, and maintaining the existing computational framework with targeted
enhancements.

Specifically, I'll focus on three key implementation steps:

1. Extend the Distribution trait with a parameters method
2. Implement parameter extraction for specific distributions
3. Integrate this approach into the existing gradient computation system

This approach provides a clean, targeted mechanism for enabling autodifferentiation with minimal disruption to the
current architecture.

The alternative strategy involving a separate trait extraction mechanism seems promising but encounters implementation
challenges due to potential field privacy constraints.

The core goal remains creating a flexible way to retrieve distribution parameters without extensive refactoring.

Adding simple getter methods to the Normal distribution provides a clean, minimal approach. These methods would allow
parameter access without breaking existing code structure, enabling straightforward parameter extraction in downstream
modules.

By implementing mean() and std() methods, we create a lightweight mechanism for retrieving distribution characteristics
while maintaining encapsulation and type safety.

The proposed changes support gradient computation workflows by facilitating parameter information retrieval across
different computational backends. This approach represents a targeted, low-overhead solution to parameter exposure.

The core challenge involves managing distribution representations between SimpleBackend and BurnBackend contexts. The
fundamental architectural constraint stems from backend-specific scalar representations and gradient propagation
requirements.

Two potential implementation strategies emerge: generic factory functions or backend-specific factory methods. The
generic approach requires more extensive API modifications, while backend-specific factories offer a more localized
intervention. The goal is maintaining clean gradient flow while minimizing disruptive changes to existing distribution
infrastructure.

The proposed implementation suggests creating specialized factory methods that handle backend-specific scalar
conversions, enabling seamless gradient computation across different computational contexts. I realize the current
approach is too complex. The pragmatic solution involves separating concerns cleanly: use Context for sampling and
SimpleBurnGradient for gradient computations. This means creating two distinct paths for different computational needs.

For sampling scenarios, the existing Context API works perfectly. When gradient computation is required, we'll leverage
SimpleBurnGradient with pure functions. To make this approach more developer-friendly, we'll provide helper utilities
that simplify writing pure functions.

The key insight is avoiding an overly complicated unified system. Instead, we'll create a clear, performant separation
between sampling and gradient tracking. If a more integrated solution becomes absolutely necessary, we'd need a
fundamental redesign of the Context to support backend-aware distributions and computational graph maintenance.

An intriguing alternative approach might involve creating a specialized "gradient context" that records operations
instead of executing them, enabling parameter tracking through operation replay. I'll track the performance
optimization strategy with minimal computational overhead. The approach involves strategic parameter management and
reference usage to minimize unnecessary cloning. By creating tracked parameters once and leveraging references, we can
efficiently integrate autodiff with the existing Context API. The key steps involve adding distribution parameter
getter methods, correctly populating DistributionInfo, and ensuring backend compatibility through careful conversion
mechanisms.

The backend conversion challenge requires careful handling of distribution traces, transitioning from SimpleBackend to
BurnBackend while preserving computational graph integrity. This necessitates a nuanced approach within the
BurnGradientComputer to manage backend transformations seamlessly.

A pragmatic proof-of-concept strategy involves hardcoded parameter extraction for known distribution types, with a
clear path toward more robust, generalized parameter retrieval in future iterations. This allows immediate progress
while maintaining a clean roadmap for long-term architectural improvements.

The immediate approach focuses on a minimal, direct solution: explicitly defining parameters for specific distribution
types during testing. By hardcoding normal distribution parameters like mean and standard deviation, we can validate
whether the underlying gradient computation mechanism functions correctly.

The core hypothesis is straightforward - if parameters are correctly specified, the BurnGradientComputer should handle
the remaining computational requirements. This targeted testing will confirm whether the fundamental approach is sound
before investing in more complex, generalized parameter extraction mechanisms.

The strategy involves three key steps: first, manually specifying distribution parameters; second, verifying
computational functionality; and third, using these insights to develop a more robust, systematic parameter handling
approach in future iterations.

I see a fundamental gradient tracking challenge where parameter injection disrupts computational graph continuity. The
core problem lies in how parameters are transferred between computational stages, breaking automatic differentiation's
core mechanism.

Two potential solutions emerge: developing a specialized gradient-preserving context or redesigning parameter
transmission to maintain computational graph integrity. The first approach requires extensive context modification,
while the second demands a more nuanced parameter passing strategy.

The critical insight is recognizing that current parameter injection techniques fundamentally compromise gradient flow,
necessitating a comprehensive rethinking of how parameters are managed during computational graph construction.

A promising direction involves storing parameter references or indices rather than cloned values, ensuring direct
computational graph connectivity. This approach could preserve gradient tracking while maintaining the flexibility of
parameter injection.

The ultimate goal is creating a mechanism that allows seamless parameter transfer without disconnecting tracked
computational elements, potentially revolutionizing how gradient-based systems handle parameter management.

A wrapper approach emerges as an elegant solution, transforming programs into pure function-like structures that can
dynamically manage parameter interactions. By creating an abstraction layer that intelligently handles parameter
mapping and context creation, we could achieve a clean integration strategy.

The proposed design involves minimal invasiveness: a lightweight struct that wraps existing programs and provides a
standardized interface for parameter interaction, potentially solving the gradient flow challenge without extensive
system redesign.

However, the fundamental architectural tension remains between sampling-oriented contexts and computational graph
requirements. The core insight is that these two systems inherently serve different computational needs - sampling
demands concrete values, while autodiff requires maintaining complex dependency tracking.

The most pragmatic path forward involves accepting this fundamental difference and maintaining two parallel but
complementary systems: a sampling-focused Context and gradient-oriented pure functions. A full integration would
necessitate a comprehensive Context redesign, introducing gradient awareness as a core architectural principle.

This approach recognizes the complexity of bridging these computational paradigms while providing a clear, principled
strategy for managing their inherent differences. I see two potential paths for integrating gradient awareness into the
Context system. The first involves a complete redesign, which would require significant architectural changes. The
second approach involves minimal modifications - adding a gradient mode flag that allows selective parameter tracking
without disrupting existing workflows.

The core challenge is maintaining computational graph integrity during parameter sampling. Current parameter storage
mechanisms inadvertently break gradient flow, which prevents seamless autodifferentiation.

By introducing a lightweight gradient mode, we could selectively enable parameter tracking with minimal invasiveness.
This approach preserves the existing Context API while providing a mechanism to inject tracked parameters directly into
computational graphs.

The proposed strategy involves a subtle but powerful modification: when gradient mode is active, sampling operations
would return tracked parameters instead of generating new ones, ensuring continuous gradient propagation.

Rust's ownership constraints complicate this implementation, creating tension between the language's single-ownership
model and the shared reference requirements of computational graphs.

I'm noticing the gradient isn't zero, which suggests partial gradient flow might be functioning. The test's expectation
of -2.0 with a small error tolerance hints at potential numerical approximation or subtle computational differences.

The problem seems more nuanced than complete graph breakdown. My investigation reveals potential issues in parameter
tracking, context retrieval, and gradient computation that might be introducing slight computational variations.

The finite differences method in the test could be masking the true nature of the autodiff implementation, potentially
explaining the near-but-not-exact gradient result.

The key breakthrough is identifying that the DistributionInfo lacks proper parameter population, which prevents
accurate gradient computation. The proposed solution involves hardcoding Normal distribution parameters to validate the
approach, providing a straightforward method to test the underlying mechanism.

The minimal verification strategy involves directly populating distribution parameters, running the test, and using the
results to guide a more comprehensive implementation of parameter extraction.

By focusing on a targeted fix in the distribution context, we can quickly determine whether the computational graph can
be successfully rebuilt for autodifferentiation. The approach prioritizes a simple, incremental validation of the
gradient computation method.

The core challenge lies in maintaining gradient flow through parameter injection, with three potential strategies:
modifying Context to be gradient-aware, preserving gradient transmission, or reconstructing computations from existing
traces.

A minimal implementation involves enhancing distribution information retrieval and ensuring the gradient computation
mechanism can seamlessly integrate with the current architecture. This targeted intervention aims to resolve autodiff
limitations with minimal system disruption.
