# Example configurations

Start with `bin/basalt serve --config basalt_config.json`. Model paths are relative to the file. Settings: [configuration](index.md).

## One GPU (32 GB)

```json
{
  "version": 2,
  "models": [{ "model": "model.basalt", "gpu": "0", "max-context": 262144, "kv": "int8" }],
  "engine": { "vram-reserve-mib": 700 },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

## Two GPUs, one model

Like the first, with `"gpu": "0,1"` and `"gpu-mode": "split"`: the layers are divided between the cards, for a context one card
does not hold ([GPUs](gpus.md#split-mode)).

## Two GPUs, more requests

Like the first, with `"gpu": "0,1"` and `"gpu-mode": "pool"`: each card holds the whole model and serves its own requests
([request pooling](gpus.md#request-pooling)).

## Images and video

Like the first, with `"vision": "dynamic"` in the model entry.

## A low-VRAM card

Like the first, with a smaller pack ([STQ packs](../models/museglimmer.md#stq-packs)), `"max-context": 65536`, `"kv": "int8"` and
`"vram-reserve-mib": 300`.

Several models: [models and the router](models.md).
