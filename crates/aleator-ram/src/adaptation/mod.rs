//! Robust Adaptive Metropolis implementation.
//!
//! This module contains the RAM algorithm that adapts the proposal
//! covariance matrix during sampling for improved efficiency.

pub mod config;
pub mod ram;
mod ram_updates; // Internal module for RAM-specific matrix operations
