#### Stridetok tokenizer

A proposed structure.
``` bash
.
├── flake.nix
├── flake.lock
└── python/                     # (Or root if you merge them)
    ├── Cargo.toml              # Rust dependencies & cdylib config
    ├── Cargo.lock              # Required for Nix Rust builds!
    ├── pyproject.toml          # Configured with maturin build-backend
    ├── src/                    # Rust source code
    │   └── lib.rs              # PyO3 #[pymodule] entry point
    └── python/                 # Pure Python source code
        └── stridetok/
            ├── __init__.py     # Re-exports Rust functions + pure Python code
            |── trainer.py      # the actual training code not hooked in yet.
            └── _core.pyi       # Optional type stubs for IDE autocomplete            
```

#### Training recipe

  SAMPLE ~1.5 - 2.0 GB of text: 40% english (fineweb-edu), 45% code (codeparrot-clean), and 15% LaTex and Math (proof-pile-2 and arxiv/AlgebraicStack slices)          
  INITIALIZE special tokens (65_280 to 65_535) to the mean + noise (std = 0.02) of the learned token embeddings rather than random values to help stabilize early RL down the road.       

  

