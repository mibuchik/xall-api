import json

import httpx
import pytest

from xall_api.config import load_config
from xall_api.router import build_model_catalog, resolve_route
from xall_api.upstream import UpstreamClient


@pytest.mark.asyncio
async def test_ion_and_com_route_to_ion_upstream_and_hom_to_primary(monkeypatch, tmp_path):
    monkeypatch.setenv("XALL_API_ION_UPSTREAM_URL", "http://ion.test/")
    cfg = load_config(tmp_path / "config.json")
    cfg.upstream_url = "http://lem.test"
    cfg.exclusive_vram_guard = False

    def upstream(request):
        host = request.url.host
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1] if host == "ion.test" else [1, 2]})
        if json.loads(request.content).get("stream") is True:
            return httpx.Response(200, text=f'data: {{"backend":"{host}"}}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, json={"backend": host})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as http:
        client = UpstreamClient(cfg, http)
        assert await client.chat_completion({"model": "xallbi-ion:latest"}) == {"backend": "ion.test"}
        assert await client.chat_completion({"model": "xallbi-com:latest"}) == {"backend": "ion.test"}
        assert await client.chat_completion({"model": "xallmi-lem:latest"}) == {"backend": "lem.test"}
        assert await client.chat_completion({"model": "xallmi-hom:latest"}) == {"backend": "lem.test"}
        assert [event async for event in client.stream_chat_completion({"model": "xallbi-com:latest"})] == [
            {"backend": "ion.test"}
        ]
        assert await client.tokenize_count("sample text", model="xallbi-com:latest") == 1
        assert await client.tokenize_count("sample text", model="xallmi-hom:latest") == 2


@pytest.mark.asyncio
async def test_peer_upstream_unloaded_when_switching_between_9b_and_moe(tmp_path):
    cfg = load_config(tmp_path / "config.json")
    cfg.upstream_url = "http://lem.test"
    cfg.ion_upstream_url = "http://ion.test"
    cfg.ollama_url = "http://ollama.test"
    cfg.exclusive_vram_guard = True
    unloaded: list[tuple[str, str]] = []

    def handler(request):
        host = request.url.host
        if host == "ollama.test":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/v1/models":
            if host == "lem.test":
                return httpx.Response(200, json={"data": [{"id": "xallmi-hom", "status": {"value": "loaded"}}]})
            return httpx.Response(200, json={"data": [{"id": "xallbi-com", "status": {"value": "unloaded"}}]})
        if request.url.path == "/models/unload":
            body = json.loads(request.content)
            unloaded.append((host, body["model"]))
            return httpx.Response(200, json={"success": True})
        return httpx.Response(200, json={"backend": host})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = UpstreamClient(cfg, http)
        res = await client.chat_completion({"model": "xallbi-com:latest"})
        assert res == {"backend": "ion.test"}
        assert unloaded == [("lem.test", "xallmi-hom")]


def test_router_resolves_hom_and_com_and_catalog_exposes_all_four(tmp_path):
    cfg = load_config(tmp_path / "config.json")
    hom = resolve_route("xallmi-hom", cfg)
    assert hom.upstream_model == "xallmi-hom:latest"
    assert hom.effort == "low"
    assert hom.thinking_budget == 512
    com = resolve_route("xallbi-com", cfg)
    assert com.upstream_model == "xallbi-com:latest"
    assert com.effort == "high"
    ids = {entry["id"] for entry in build_model_catalog(cfg)}
    assert {"xallmi-lem", "xallmi-hom", "xallbi-ion", "xallbi-com", "xall-auto"} <= ids
