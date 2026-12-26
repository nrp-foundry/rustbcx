# Architecture Overview — rustbcx

> Keep this document concise and high-signal so any engineer or coding agent can understand the system in one read. Update it when boundaries or data flows change.

## System Summary

Pure-Rust GPU texture compression pipeline: `rgbcx.rs`, `bc2.rs`, `bc6h*.rs`, `bc7*.rs`, `rdo_bc_encoder.rs`, and `ert.rs` implement bit-exact block codecs over `lanes.rs`/`fmath.rs`, while `image.rs`, `texture.rs`, `dds.rs`, and `ktx.rs` handle mipmaps, I/O, and containers.

## Components & Boundaries

| Component | Location | Responsibility |
| :--- | :--- | :--- |
| _TBD_ | _TBD_ | _Populate as core modules are created._ |

## Key Invariants & Contracts

`#![forbid(unsafe_code)]`, thread-count-independent and `nightly-simd`-invariant bit-exact output matching reference C++/ISPC encoders, zero-dependency `#![no_std]` core under `--no-default-features`, and only sister `*_nrp` optional dependencies.

## External Integrations & Data Stores

- _List external APIs, databases, queues, or third-party services as they are added._

## Decision History

Significant architectural choices are recorded in [`docs/decisions/`](./decisions/0000-template.md).
