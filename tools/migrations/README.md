# Migration

`config_v1_to_v2.py` turns a single-model server config (`"server"` naming the model, `"engine"` its flags) into the v2
shape with `"models"`, which is what the server reads ([configuration](../../docs/configuration/models.md)). The old file
is only read: it prints the new one, or writes it to a new file with `-o`.

```sh
python3 tools/migrations/config_v1_to_v2.py basalt_config.json -o basalt_config.v2.json
```
