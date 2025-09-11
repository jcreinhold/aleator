# Coherence Theorem for Monoidal Categories

## The Uniqueness Question

In mathematics, we often need canonical ways to identify different representations of the same structure. When working with tensor products—the mathematical framework underlying quantum mechanics, topology, and theoretical computer science—we encounter a fundamental question: are the "obvious" isomorphisms between different parenthesizations actually unique?

Consider combining four vector spaces V, W, X, Y using tensor products. There are five ways to parenthesize this product, from ((V⊗W)⊗X)⊗Y to V⊗(W⊗(X⊗Y)). Between any two parenthesizations, there's a "natural" isomorphism built from basic reassociation maps. But here's the catch: there might be multiple paths of reassociations connecting the same two parenthesizations. Do these different paths yield the same isomorphism?

This isn't just pedantry. In quantum computing, different sequences of operations must compose consistently. In topology, invariants defined using tensor products must be well-defined. Without uniqueness of these canonical isomorphisms, the entire mathematical framework becomes ambiguous—we wouldn't know if two seemingly equivalent constructions actually gave the same result.

Mac Lane's coherence theorem, proved in 1963, provides the definitive answer: yes, all paths yield the same isomorphism, provided two simple axioms hold. This result underpins our ability to write expressions like A ⊗ B ⊗ C ⊗ D without parentheses, confident that any way of interpreting them gives the same result.

## Building the Mathematical Framework

A monoidal category captures the abstract structure of "things that can be combined associatively." Let me build this up piece by piece.

Start with a category 𝒞 containing objects (think: vector spaces, quantum states, data types) and morphisms between them (think: linear maps, quantum operations, functions). The key addition is a tensor product operation ⊗ : 𝒞 × 𝒞 → 𝒞 that combines any two objects into one, along with a unit object I that serves as an identity for this operation.

Now here's the crucial subtlety: the tensor product need not be strictly associative. The objects (A ⊗ B) ⊗ C and A ⊗ (B ⊗ C) might be genuinely different. To handle this, we introduce natural isomorphisms that translate between parenthesizations:

- The **associator** α\_{A,B,C}: (A ⊗ B) ⊗ C → A ⊗ (B ⊗ C)
- The **left unitor** λ_A: I ⊗ A → A
- The **right unitor** ρ_A: A ⊗ I → A

These isomorphisms must satisfy two coherence conditions:

### The Pentagon Axiom

For any four objects A, B, C, D, this diagram must commute:

```text
((A ⊗ B) ⊗ C) ⊗ D ─────α────→ (A ⊗ B) ⊗ (C ⊗ D)
        │                              │
        │α⊗id                          │α
        ↓                              ↓
(A ⊗ (B ⊗ C)) ⊗ D                A ⊗ (B ⊗ (C ⊗ D))
        │                              ↑
        │α                            │id⊗α
        ↓                              │
    A ⊗ ((B ⊗ C) ⊗ D) ───────────────┘
```

This axiom ensures that the five ways to parenthesize four objects form a coherent system—any path around the pentagon gives the same composite morphism.

### The Triangle Axiom

For any objects A and B:

```text
(A ⊗ I) ⊗ B ─────α────→ A ⊗ (I ⊗ B)
      │                        │
      │ρ⊗id                    │id⊗λ
      ↓                        ↓
      A ⊗ B ←─────────────────┘
                  =
```

This ensures that removing units interacts coherently with reassociation.

## The Coherence Theorem

**Theorem (Mac Lane, 1963).** Let (𝒞, ⊗, I, α, λ, ρ) be a monoidal category whose associator and unitors satisfy the pentagon and triangle axioms. Then any two morphisms with the same source and target, built by composing associators, unitors, identities, and tensor products, must be equal.

This theorem tells us that there's exactly one canonical isomorphism between any two parenthesizations, no matter how we build it from basic operations.

## Proof by Normalization

The proof strategy transforms the abstract categorical question into a concrete problem about rewriting expressions. We'll show that every parenthesized expression can be systematically rewritten to a unique standard form, and that the morphisms in the category correspond exactly to these rewriting paths.

### Step 1: Terms and Normal Forms

A **term** represents a way to parenthesize objects:

- Any object A is a term
- The unit I is a term
- If s and t are terms, then s ⊗ t is a term

We declare a term to be in **right-normal form** when all parentheses associate to the right: A ⊗ (B ⊗ (C ⊗ (D ⊗ ...))).

### Step 2: The Rewriting System

Define three rewrite rules:

**Main rule:** (s ⊗ t) ⊗ u → s ⊗ (t ⊗ u)
**Unit rules:** I ⊗ s → s and s ⊗ I → s

Each rule corresponds to applying an associator or unitor in the category.

### Step 3: Termination

Every rewriting sequence must terminate. To prove this, count the left-associated parentheses:

m((s ⊗ t) ⊗ u) = 1 + m(s) + m(t) + m(u)
m(s ⊗ (t ⊗ u)) = m(s) + m(t) + m(u)

Each rewrite decreases this count by 1, and since it can't go negative, rewriting must stop.

### Step 4: Local Confluence

The critical question: when two different rewrites apply to the same term, can their results be brought back together?

Consider ((A ⊗ B) ⊗ C) ⊗ D. We might rewrite it two ways:

Path 1: ((A ⊗ B) ⊗ C) ⊗ D → (A ⊗ B) ⊗ (C ⊗ D) → A ⊗ (B ⊗ (C ⊗ D))

Path 2: ((A ⊗ B) ⊗ C) ⊗ D → (A ⊗ (B ⊗ C)) ⊗ D → A ⊗ ((B ⊗ C) ⊗ D) → A ⊗ (B ⊗ (C ⊗ D))

Both reach the same normal form. The pentagon axiom guarantees that these different sequences of associators compose to the same morphism. Similarly, the triangle axiom handles interactions between units and association.

### Step 5: Global Confluence via Newman's Lemma

Newman's Lemma (1942) provides the key insight: any terminating system with local confluence has global confluence. This means every term has a unique normal form, regardless of how we rewrite it.

### Step 6: From Rewriting to Coherence

Each morphism between parenthesizations corresponds to a rewriting sequence. Since all sequences reach the same normal form, and the path to normal form is unique, all morphisms between the same endpoints must be equal. This completes the proof.

## A Concrete Example

Let's trace through transforming ((A ⊗ B) ⊗ C) ⊗ D to A ⊗ (B ⊗ (C ⊗ D)) via two different paths:

**Direct path:** Apply associators systematically from left to right:

- ((A ⊗ B) ⊗ C) ⊗ D → (A ⊗ (B ⊗ C)) ⊗ D via α\_{A⊗B,C} ⊗ id_D
- (A ⊗ (B ⊗ C)) ⊗ D → A ⊗ ((B ⊗ C) ⊗ D) via α\_{A,B⊗C,D}
- A ⊗ ((B ⊗ C) ⊗ D) → A ⊗ (B ⊗ (C ⊗ D)) via id*A ⊗ α*{B,C,D}

**Alternative path:** Associate the outer products first:

- ((A ⊗ B) ⊗ C) ⊗ D → (A ⊗ B) ⊗ (C ⊗ D) via α\_{A⊗B,C,D}
- (A ⊗ B) ⊗ (C ⊗ D) → A ⊗ (B ⊗ (C ⊗ D)) via α\_{A,B,C⊗D}

The theorem guarantees both composite morphisms are equal—we don't need to verify this manually.

## Why This Matters

Mac Lane's theorem provides the foundation for working with tensor products throughout mathematics and physics. In quantum mechanics, it ensures that composite systems are well-defined regardless of how we group subsystems. In topology, it guarantees that invariants constructed using tensor products don't depend on arbitrary choices in their definition. In computer science, it underlies the semantics of parallel composition in programming languages.

The proof technique—reducing categorical coherence to term rewriting—has influenced both mathematics and computer science. Modern proof assistants use similar strategies to verify complex mathematical constructions. The connection between abstract category theory and concrete computational procedures runs deeper than one might expect.

Perhaps most remarkably, just two axioms—the pentagon and triangle—generate all the coherence needed for arbitrarily complex expressions. This economy reveals something fundamental about the nature of mathematical composition.

## Further Exploration

To deepen your understanding, work through the pentagon axiom in the category of vector spaces, verifying explicitly that both paths give the same linear transformation. Study how coherence extends to braided and symmetric monoidal categories, where objects can also be permuted. Mac Lane's original 1963 paper provides historical context and alternative proofs. For a modern perspective connecting these ideas to physics and computer science, Selinger's 2011 survey of graphical languages offers an excellent starting point where coherence becomes visually apparent through string diagrams.

## References

1. Mac Lane, S. (1963). Natural associativity and commutativity. *Rice University Studies* 49(4), 28-46.
2. Beylin, I. and Dybjer, P. (1996). Extracting a proof of coherence for monoidal categories from a proof of normalization for monoids. In: *Types for Proofs and Programs, TYPES 1995*, Lecture Notes in Computer Science 1158, 47-61. Springer.
3. Lafont, Y. (2003). Towards an algebraic theory of Boolean circuits. *Journal of Pure and Applied Algebra* 184(2-3), 257-310. [Note: Referenced for its application of rewriting techniques to algebraic structures]
4. Newman, M.H.A. (1942). On theories with a combinatorial definition of equivalence. *Annals of Mathematics* 43(2), 223-243.
5. Selinger, P. (2011). A survey of graphical languages for monoidal categories. In: *New Structures for Physics*, Lecture Notes in Physics 813, 289-355. Springer.
