# Manifold videos: RAW activations

Every video here shows **raw activations**: the model's own residual-stream vectors (GPT-2 layer 7 for the gate;
the embedding and after each layer for the board models), **before any SAE or BSF**. SAE- and BSF-space versions
(pre-registration 03) will go in separate, clearly named folders (`*_sae_batchtopk`, `*_bsf_vanilla`).

- `gate/<run>__<concept>.mp4`: PCA | MDS | UMAP of the 12 months / 7 days from step 0 to early stopping.
- `board/<model>.mp4`: PCA | MDS | UMAP of the 64 squares over 54 checkpoints, three layers.
- `board_map_forcing/<model>.mp4`: the same for the pre-registration 07 map-forcing models (each square along a training
  walk hidden with probability 0.5; trained on Modal A100s).
Each checkpoint is embedded on its own and aligned to the previous one; frames between checkpoints are interpolated;
each frame is rescaled to the same size. Descriptive only.
