# Product overview

## Goal

Build an AI agent that helps reproduce antenna papers: parse sources, organize geometry/materials/feeds/ports/boundaries/solves/metrics, detect gaps and conflicts, plan modeling and checks, drive constrained tools, and produce Chinese reports with traceable evidence.

The first validation case is a 1×8 mmWave magnetoelectric dipole array (C01). The product must also support another paper (C02) and boundary failures (C03). It does **not** claim automatic reproduction of arbitrary antennas.

## Capability status (G01)

| Area | Status |
| --- | --- |
| Offline inventory / validate-config / RAG / agent CLI | **Implemented** (offline/scripted paths) |
| Layered knowledge library (`kb` CLI, W05/W05-R) | **Implemented** (case/shared policy, immutable revisions, route→citation) |
| Wheel build + unique install identity | **Implemented locally**; remote CI not required for batch handoff |
| LangGraph deterministic workflow (F01) | **Implemented** (optional `[workflow]`) |
| Document chunking + keyword / E5+Chroma (F02/F03) | **Implemented** (optional `[rag]`; offline cache) |
| DeepSeek client + Agentic RAG + SQLite resume | Implemented offline/scripted; live DeepSeek not verified without budget |
| HFSS readonly + constrained modeling-build (no solve) | **Implemented** via bridge `.venv`; solve still unauthorized |
| Cross-paper migration acceptance | Planned |

## Data workspace vs source tree

Application code lives under `src/`. Runtime inputs and generated reports live in a **data workspace** selected by `--workspace` or `ANTENNA_AGENT_WORKSPACE`. The package install directory is never used as the default data root.
