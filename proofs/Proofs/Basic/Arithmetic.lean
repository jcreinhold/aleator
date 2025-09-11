import Mathlib.Data.Nat.Basic

/-!
# Basic Arithmetic Lemmas for Mac Lane's Coherence Theorem

## Purpose

This module contains foundational arithmetic lemmas needed for the coherence theorem.
We provide **term-based proofs** with detailed explanations of every expression,
showing how proofs are constructed from first principles in Lean 4.

## Mathematical Context

Mac Lane's coherence theorem uses lexicographic ordering on (size, leftParenCount)
pairs to prove termination. The arithmetic lemmas here support those complexity
measure calculations.

## Why Term-Based Proofs?

Term-based proofs show the actual proof objects that Lean's type checker validates.
Every proof is just a term of the appropriate type. Understanding these terms
helps understand what Lean is actually doing under the hood.
-/

namespace Proofs.Basic.Arithmetic

/-! ## The Key Inequality for Mac Lane's Theorem -/

/--
**Theorem**: Rearranging addition with an extra 1 increases the sum.

**Mathematical Statement**: a + (b + c) < 1 + (a + b) + c

**Why This Matters**: This inequality shows that when we apply the associativity
rewrite (s ⊗ t) ⊗ u → s ⊗ (t ⊗ u), the leftParenCount decreases. The left side
corresponds to the right-associated form, the right side to the left-associated form.

**Proof Strategy**: Show both sides are rearrangements of a + b + c, but the
right side has an additional 1, making it larger.
-/
def add_one_greater (a b c : ℕ) : a + (b + c) < 1 + (a + b) + c :=
  -- We'll build this proof by composing several pieces

  -- **Step 1**: Establish that a + (b + c) = (a + b) + c using associativity
  --
  -- **Eq.symm**: Symmetry of equality
  -- Type: {α : Sort u} → {a b : α} → a = b → b = a
  --
  -- add_assoc a b c proves: (a + b) + c = a + (b + c)
  -- Eq.symm reverses it: a + (b + c) = (a + b) + c
  let left_eq : a + (b + c) = (a + b) + c := Eq.symm (Nat.add_assoc a b c)

  -- **Step 2**: Show that 1 + (a + b) + c = ((a + b) + c) + 1
  --
  -- First, 1 + (a + b) + c = 1 + ((a + b) + c) by associativity
  -- This uses add_assoc with arguments 1, (a + b), c
  let step2a : 1 + (a + b) + c = 1 + ((a + b) + c) :=
    Nat.add_assoc 1 (a + b) c

  -- Second, 1 + ((a + b) + c) = ((a + b) + c) + 1 by commutativity
  -- **Nat.add_comm**: Commutativity of natural number addition
  -- Type: ∀ (n m : ℕ), n + m = m + n
  let step2b : 1 + ((a + b) + c) = ((a + b) + c) + 1 :=
    Nat.add_comm 1 ((a + b) + c)

  -- **Eq.trans**: Transitivity of equality
  -- Type: {α : Sort u} → {a b c : α} → a = b → b = c → a = c
  -- Combines step2a and step2b
  let right_eq : 1 + (a + b) + c = ((a + b) + c) + 1 :=
    Eq.trans step2a step2b

  -- **Step 3**: Apply these equalities to transform n < n + 1
  --
  -- **Nat.lt_succ_self**: Every natural number is less than its successor
  -- Type: ∀ (n : ℕ), n < n.succ
  -- Note: n.succ is the same as n + 1
  let base_ineq : (a + b) + c < ((a + b) + c) + 1 :=
    Nat.lt_succ_self ((a + b) + c)

  -- **Step 4**: Use the equalities to get our desired inequality
  --
  -- **▸ (transport)**: Substitution along an equality
  -- Notation for Eq.subst, but with better type inference
  -- If h : a = b and p : P a, then h ▸ p : P b
  --
  -- We have:
  -- - left_eq : a + (b + c) = (a + b) + c
  -- - right_eq : 1 + (a + b) + c = ((a + b) + c) + 1
  -- - base_ineq : (a + b) + c < ((a + b) + c) + 1
  --
  -- First, right_eq ▸ base_ineq gives us:
  --   (a + b) + c < 1 + (a + b) + c
  --
  -- Then, left_eq ▸ (right_eq ▸ base_ineq) gives us:
  --   a + (b + c) < 1 + (a + b) + c
  left_eq ▸ right_eq ▸ base_ineq

/-! ## Verification Examples -/

-- Let's verify our proofs work with concrete values
example : (2 + 3) + 4 = 2 + (3 + 4) := Nat.add_assoc 2 3 4

example : 5 + (7 + 3) < 1 + (5 + 7) + 3 := add_one_greater 5 7 3

-- We can also inspect the proof terms themselves
#check add_one_greater
-- Output: add_one_greater : (a b c : ℕ) → a + (b + c) < 1 + (a + b) + c

/-! ## Understanding Proof Terms

**Key Concepts**:

1. **Every proof is a term**: In Lean's type theory, propositions are types and
   proofs are terms inhabiting those types.

2. **Type checking = Proof checking**: When Lean accepts our term, it has verified
   the proof is correct by checking the term has the claimed type.

3. **Computation = Simplification**: Many proofs work because terms compute to
   the same normal form (like how (a + b) + 0 and a + (b + 0) both reduce to a + b).

4. **Recursion = Induction**: Nat.recOn implements mathematical induction as recursion
   on the structure of natural numbers.

5. **Function application = Modus ponens**: Applying a function of type A → B to
   a term of type A gives a term of type B, just like modus ponens in logic.
-/

end Proofs.Basic.Arithmetic
