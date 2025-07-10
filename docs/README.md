# Aleator Documentation: Understanding Probabilistic Programming

This documentation helps you understand how probabilistic programming works and when to use it. Instead of just teaching syntax, it explains the underlying concepts that make probabilistic programming powerful.

## What You'll Find Here

These documents answer deeper questions about probabilistic programming:

- Why does it work this way?
- When should I use this approach?
- How do the pieces fit together?
- What are the trade-offs?

Each document focuses on understanding rather than step-by-step instructions.

## The Documents

### [About Probabilistic Programming](about-probabilistic-programming.md)

**Start here.** Why write programs that express uncertainty? How is this different from regular programming? Covers the core idea through real examples like A/B testing and user churn analysis.

### [About the Aleator Architecture](about-aleator-architecture.md)

**Why Aleator works this way.** How do you build a system where programs can change their minds? Explains design decisions through practical examples like debugging 3D printers.

### [About Bayesian Inference](about-bayesian-inference.md)

**The detective story of data.** How do you work backward from observations to causes? Covers the three main inference approaches with honest assessments of when each works.

### [About Forward and Inverse Problems](about-forward-and-inverse-problems.md)

**The asymmetry of prediction.** Why is predicting easy but explaining hard? Uses real examples from medical imaging, climate science, and seismology.

### [About Uncertainty Quantification](about-uncertainty-quantification.md)

**Knowing what you don't know.** How do you turn vague doubts into precise confidence intervals? Practical focus on load testing, capacity planning, and decision making.

### [About Performance and Scalability](about-performance-and-scalability.md)

**The reality check.** Probabilistic programming is slow—here's how to make it work anyway. Honest assessment of costs, benefits, and optimization strategies.

## How to Read This

**If you're new to probabilistic programming:** Start with "About Probabilistic Programming" to get the big picture, then read others as needed.

**If you're a practitioner:** Each document stands alone. Jump to whatever concepts you want to understand better.

**If you're a researcher:** The documents connect Aleator's implementation to broader theoretical considerations.

## What This Isn't

This documentation doesn't teach:

- How to install Aleator (see main [README](../README.md))
- Step-by-step tutorials (see [TUTORIALS.md](../TUTORIALS.md))
- API reference (see generated docs)
- Specific code examples (see [examples](../examples/) directory)

Instead, it explains the conceptual foundation that makes those other resources useful.

## The Writing Philosophy

These documents follow Orwell's rules for clear writing:

- Use short words where long ones don't add clarity
- Cut unnecessary words
- Prefer active voice
- Avoid jargon when everyday English works
- Connect abstract ideas to concrete examples

The goal: you should be able to understand these concepts sitting on your couch, not hunched over a terminal.

## Beyond Aleator

While these documents use Aleator examples, the concepts apply to any probabilistic programming system. Understanding these ideas will help you with Stan, PyMC, Pyro, or whatever comes next.
