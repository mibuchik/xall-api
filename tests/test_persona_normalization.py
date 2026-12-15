from __future__ import annotations

from xall_api.app import _normalize_xall_model_persona


def test_rewrites_mismatched_lem_persona_on_nam_com_hom_ion() -> None:
    stale_lem_sys = (
        "Ты — XaLLmi LeM (9B), автономный ИИ-инженер по коду, архитектуре и интерфейсам от компании XaLL AI.\n"
        "На вопросы о том, кто ты, какая модель и кто тебя создал, отвечай прямо и уверенно: ты XaLLmi LeM (9B параметров).\n"
        "Стиль: отвечай плотно.\n\nProject context: keep strict TypeScript."
    )
    for model, expected in [
        ("xallbi-nam:latest", "XaLLbi NaM (73B)"),
        ("xallbi-com:latest", "XaLLbi CoM"),
        ("xallbi-ion:latest", "XaLLbi IoN"),
        ("xallmi-hom:latest", "XaLLmi HoM (9B Compact)"),
    ]:
        out = _normalize_xall_model_persona(
            {"model": model, "messages": [{"role": "system", "content": stale_lem_sys}, {"role": "user", "content": "привет"}]}
        )
        sys_txt = out["messages"][0]["content"]
        assert expected in sys_txt
        assert "XaLLmi LeM" not in sys_txt
        assert "Project context: keep strict TypeScript." in sys_txt


def test_preserves_matching_and_custom_non_xall_system_prompts() -> None:
    custom = {"model": "xallbi-nam:latest", "messages": [{"role": "system", "content": "Reply in JSON only."}]}
    assert _normalize_xall_model_persona(custom) is custom
