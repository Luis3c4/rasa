# llama-vmml — vLLM + GGUF Setup

Servidor local de inferencia con vLLM 0.17.0 usando modelos GGUF cuantizados.

## Requisitos

- Python 3.10+
- vLLM 0.17.0
- GPU NVIDIA (probado en RTX 50xx / Blackwell)

```bash
python -m venv .venv
source .venv/bin/activate
pip install vllm
```

---

## Iniciar el servidor

```bash
vllm serve bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q5_K_M \
  --tokenizer meta-llama/Meta-Llama-3.1-8B-Instruct \
  --hf-config-path meta-llama/Meta-Llama-3.1-8B-Instruct \
  --dtype float16 \
  --swap-space 1 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 6752
```

### Explicación de cada flag

| Flag | Valor | Descripción |
|------|-------|-------------|
| `bartowski/...:Q5_K_M` | `repo_id:quant_type` | Formato para cargar GGUF directo desde HuggingFace. El sufijo (Q4_K_M, Q5_K_M, etc.) indica el nivel de cuantización. |
| `--tokenizer` | repo HF del modelo base | El tokenizer del repo GGUF suele estar incompleto o ausente. Se usa el del modelo original sin cuantizar. |
| `--hf-config-path` | repo HF del modelo base | El repo GGUF no tiene `config.json`. Este flag le dice a vLLM de dónde descargar la configuración del modelo. |
| `--dtype float16` | `float16` | GGUF no soporta `bfloat16` (el default en GPUs Ampere+). En Blackwell (RTX 50xx) es obligatorio usar `float16` o `float32`. |
| `--swap-space` | GiB | Memoria CPU usada como swap para el KV cache cuando la VRAM se agota. Valor recomendado: 1–2 GiB. |
| `--gpu-memory-utilization` | 0.0–1.0 | Fracción de VRAM que vLLM puede usar. Si hay otros procesos usando la GPU, bájalo. |
| `--max-model-len` | tokens | Longitud máxima de contexto (prompt + respuesta). Limitado por la VRAM disponible para el KV cache. |

---

## Cómo calcular los valores según tu GPU

### `--gpu-memory-utilization`

```
utilization = VRAM_libre_al_iniciar / VRAM_total

Ejemplo: 6.88 GiB libres / 7.96 GiB total = 0.864 → usar 0.85
```

Consulta la VRAM libre antes de iniciar vLLM:
```bash
nvidia-smi --query-gpu=memory.free,memory.total --format=csv
```

### `--max-model-len`

El KV cache crece linealmente con la longitud de contexto. Si vLLM falla con el mensaje
`KV cache is needed... larger than available`, usa el valor máximo que sugiere el error:

```
ValueError: ... the estimated maximum model length is 6752.
→ usar --max-model-len 6752  (o menos para dejar margen)
```

Regla general por VRAM disponible para KV cache:

| VRAM para KV cache | max-model-len aprox. |
|--------------------|----------------------|
| ~0.8 GiB           | ~6 000                |
| ~2 GiB             | ~16 000               |
| ~4 GiB             | ~32 000               |
| ~8 GiB             | ~65 000               |

> El valor exacto depende del modelo, número de heads y dtype usado.

---

## Probar el servidor

```bash
python test_model.py
```

O directamente con curl:

```bash
curl http://localhost:8000/health

curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q5_K_M",
    "messages": [{"role": "user", "content": "Hola, ¿cómo estás?"}],
    "max_tokens": 128
  }'
```

---

## Variantes de cuantización disponibles

El repo `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` ofrece varios niveles.
Menor número = menos VRAM, menor calidad:

| Quant | VRAM aprox. | Calidad |
|-------|-------------|---------|
| Q2_K  | ~3 GiB      | Baja    |
| Q4_K_M| ~5 GiB      | Media   |
| Q5_K_M| ~6 GiB      | Alta    |
| Q8_0  | ~8.5 GiB    | Máxima  |

Cambia el sufijo en el comando para usar otra variante:
```bash
vllm serve bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_M ...
```
