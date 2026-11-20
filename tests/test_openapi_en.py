"""API dokümantasyonunun İngilizce sürümü eksiksiz mi.

/docs İngilizce açıldığında açıklamalar /openapi.en.json'dan gelir (çeviriler api/openapi_en.py).
api/main.py'ye yeni bir açıklama eklenip çevirisi unutulursa bu test kırılır.

    python tests/test_openapi_en.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("SUPABASE_URL", "")
os.environ.setdefault("SUPABASE_KEY", "")

from api import main as api_main  # noqa: E402
from api.openapi_en import EN, translatable_strings, translate  # noqa: E402


def test_every_doc_string_has_english():
    missing = sorted(translatable_strings(api_main.app.openapi()) - set(EN))
    assert not missing, "Çevirisi eksik metin(ler):\n" + "\n".join(f"  - {m}" for m in missing)


def test_translation_keeps_structure():
    spec = api_main.app.openapi()
    en = translate(spec)
    assert en["paths"].keys() == spec["paths"].keys()
    assert en["components"]["schemas"].keys() == spec["components"]["schemas"].keys()
    # etiket adları hem listede hem uç noktalarda aynı çevrilmiş olmalı (sayfa gruplamayı adla yapar)
    names = {t["name"] for t in en["tags"]}
    used = {tag for item in en["paths"].values() for op in item.values() for tag in op.get("tags", [])}
    assert used <= names, used - names
    assert spec["info"]["description"] != en["info"]["description"]


def test_unused_translations():
    # Silinmiş açıklamaların çevirileri birikmesin (uyarı değil, hata: sözlük şemayla aynı kalsın)
    stale = sorted(set(EN) - translatable_strings(api_main.app.openapi()))
    assert not stale, "Şemada artık olmayan çeviri(ler):\n" + "\n".join(f"  - {s}" for s in stale)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"OK    {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} geçti")
    sys.exit(1 if failed else 0)
