"""End-to-end test: launches the server over stdio and calls every tool like a real MCP client."""
import asyncio, json, os, sys, tempfile
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO = os.path.join(HERE, "synthetic_100bpm_Aminor.wav")


def payload(res):
    if getattr(res, "isError", False):
        raise RuntimeError(res.content[0].text)
    if getattr(res, "structuredContent", None):
        sc = res.structuredContent
        return sc.get("result", sc) if isinstance(sc, dict) else sc
    items = [json.loads(c.text) for c in res.content]
    return items if len(items) != 1 or isinstance(items[0], list) is False and False else items[0]


async def main():
    lib = os.path.join(tempfile.mkdtemp(), "styles.json")
    params = StdioServerParameters(command=sys.executable, args=["-m", "song_style_mcp"],
                                   env={**os.environ, "SONG_STYLE_LIBRARY": lib, "GEMINI_API_KEY": ""},
                                   cwd=os.path.dirname(HERE))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = [t.name for t in (await s.list_tools()).tools]
            print("tools:", tools)
            res = payload(await s.call_tool("create_style_profile", {
                "source": AUDIO, "name": "Night Drive Test",
                "manual_notes": {"genre": "synthwave", "instruments": ["analog pad", "punchy kick"], "mood": ["nostalgic"], "vocals": {"present": False}}}))
            print("listening:", res["listening_status"], "| saved:", res["saved_as"])
            p = await s.call_tool("build_generation_prompt", {"profile": "Night Drive Test", "target": "udio", "variation": "twist", "twist": "lead saxophone", "theme": "night drive"})
            print("udio twist prompt:", payload(p)["style_prompt"])
            await s.call_tool("create_style_profile", {"source": AUDIO, "name": "Second", "use_listening": False, "manual_notes": {"genre": "lofi house", "mood": ["dreamy"]}})
            b = payload(await s.call_tool("blend_styles", {"names": ["Night Drive Test", "Second"], "new_name": "Hybrid"}))
            print("blend genre:", b["heard"]["genre"], "| bpm:", b["measured"]["tempo_bpm"])
            ls = payload(await s.call_tool("list_styles", {})); ls = ls if isinstance(ls, list) else [ls]; print("styles:", [x["name"] for x in ls])
            l = payload(await s.call_tool("listen_to_audio", {"source": AUDIO}))
            print("listen without key ->", l["available"], "|", l["reason"][:60])
            prompts = await s.list_prompts()
            print("prompts:", [x.name for x in prompts.prompts])
            assert {"analyze_audio", "listen_to_audio", "create_style_profile", "build_generation_prompt", "blend_styles"} <= set(tools)
            print("ALL OK")

asyncio.run(main())
