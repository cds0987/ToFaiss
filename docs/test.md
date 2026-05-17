# Hướng dẫn chạy test

## Cách chạy đúng

```bash
pytest
```

Chạy không có argument — pytest tự động dùng `testpaths` đã cấu hình trong `pyproject.toml`:

```toml
testpaths = ["tests/general", "tests/production"]
```

**Kết quả mong đợi:** 308 passed, 1 xfailed (HNSW delete not supported — expected).

---

## Các lệnh hữu ích

```bash
# Chạy toàn bộ general + production tests
pytest

# Chạy một file cụ thể
pytest tests/general/test_store.py -v

# Chạy một test cụ thể
pytest tests/general/test_load.py::test_does_not_mix_local_index_with_hf_metadata -v

# Chạy integration tests (cần HF credentials trong .env)
pytest tests/integration/ --run-hf
```

---

## Cấu trúc thư mục test

```
tests/
├── conftest.py              # Stub huggingface_hub, shared fixtures
├── general/                 # Unit + functional tests (chạy mặc định)
│   ├── test_async_basic.py
│   ├── test_config.py
│   ├── test_idmap.py
│   ├── test_index_manager.py
│   ├── test_ivf_indexes.py
│   ├── test_load.py
│   ├── test_mutation_guard.py
│   ├── test_non_ivf.py
│   ├── test_pca.py
│   ├── test_pq_sq_lsh.py
│   ├── test_save_load_roundtrip.py
│   ├── test_store.py
│   ├── test_store_local.py
│   └── test_validation.py
├── production/              # Performance + stress + thread-safety (chạy mặc định)
│   ├── test_async_performance.py
│   ├── test_stress.py
│   └── test_thread_safety.py
└── integration/             # Tests thật với HuggingFace Hub (KHÔNG chạy mặc định)
    ├── conftest.py
    ├── test_hf_utils.py
    └── test_store_hf.py
```

---

## Lỗi đã gặp: test_load.py bị treo khi chạy `pytest tests/`

### Triệu chứng

Khi chạy `pytest tests/` (bao gồm cả thư mục `tests/integration/`), test sau đây bị **treo vô thời hạn**:

```
tests/general/test_load.py::test_does_not_mix_local_index_with_hf_metadata
```

Test này chạy bình thường (0.17s) khi chạy đơn lẻ.

### Nguyên nhân

`tests/integration/conftest.py` chạy code ở **module-level** (ngoài fixture) khi pytest thu thập tests:

```python
# Xóa stub huggingface_hub do tests/conftest.py đã đặt
for _mod in list(sys.modules):
    if _mod == "huggingface_hub" or _mod.startswith("huggingface_hub."):
        del sys.modules[_mod]

# Xóa toàn bộ libs.* đã import
for _mod in list(sys.modules):
    if _mod.startswith("libs.") or _mod == "libs":
        del sys.modules[_mod]
```

Việc xóa stub `huggingface_hub` khiến các lần import `libs.*` sau đó dùng **thư viện thật**, bỏ qua mock của `tests/conftest.py`. Khi `test_load.py` chạy sau đó, mock `_load_hf_artifacts` không hoạt động đúng và hàm thật được gọi — dẫn đến request mạng thật tới HuggingFace Hub bị treo.

### Giải pháp

Không chạy `pytest tests/`. Luôn dùng:

```bash
pytest
```

Integration tests phải chạy **riêng biệt**, chỉ khi có HF credentials:

```bash
pytest tests/integration/
```
