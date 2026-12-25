import importlib.util


def test_bundled_page_matches_its_sources(request):
    folder = request.config.rootpath / "web"
    spec = importlib.util.spec_from_file_location("web_build", folder / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    built = (folder / "aodl_bench.html").read_text(encoding="utf-8")
    assert built == module.bundle(), "run: python web/build.py"
    assert "<script src=" not in built
