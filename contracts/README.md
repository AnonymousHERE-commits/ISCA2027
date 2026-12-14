# Arithmetic contracts

[Repository home](../README.md) · [Source and validation guide](../docs/STATUS.md)

The contract fixes the arithmetic and interface decisions shared by the reference, PL, AIE and PS consumers. Generated sources carry a canonical manifest hash; a release and its host runtime must agree on that identity.

| File | Purpose |
|---|---|
| `manifest.paper.json` | Paper-derived seed from the earlier manuscript revision identified by its embedded SHA-256. Unspecified fields remain explicit. |
| `manifest.dev.json` | Development profile with ABI definitions, design decisions and synthetic calibration used by the committed tests. |
| `../generated/DECISIONS.md` | Generated explanation of resolved, synthetic and unresolved values. |
| `../detector/export_spec.json` | Generated inventory of values an image-trained model export must supply. |

```bash
make contract
make check-generated
```

The current manuscript and plot data live under [paper/](../paper/README.md). Updating a paper table does not update the executable contract: arithmetic changes require a versioned manifest, regenerated consumers, new reference vectors and the corresponding conformance checks. In particular, retain the `deployable` flag until the required model export and hardware release exist for that identity.
