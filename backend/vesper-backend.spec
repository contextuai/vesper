# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, collect_dynamic_libs

hiddenimports = ['uvicorn.logging', 'uvicorn.loops', 'uvicorn.loops.auto', 'uvicorn.protocols', 'uvicorn.protocols.http', 'uvicorn.protocols.http.auto', 'uvicorn.protocols.websockets', 'uvicorn.protocols.websockets.auto', 'uvicorn.lifespan', 'uvicorn.lifespan.on', 'sqlite3', 'aiosqlite', 'apscheduler', 'apscheduler.schedulers.background', 'apscheduler.jobstores.sqlalchemy', 'sqlalchemy', 'pydantic', 'pydantic_settings', 'anyio', 'anyio._backends', 'anyio._backends._asyncio', 'starlette', 'sse_starlette', 'httpx', 'httpx_sse', 'multipart', 'certifi']
hiddenimports += collect_submodules('apscheduler.triggers')
hiddenimports += collect_submodules('strands')
hiddenimports += collect_submodules('strands_tools')
hiddenimports += collect_submodules('mcp', filter=lambda name: not name.startswith('mcp.cli'))
hiddenimports += collect_submodules('pydantic')
hiddenimports += ['onnxruntime', 'huggingface_hub', 'tokenizers', 'tqdm']
hiddenimports += collect_submodules('huggingface_hub')
hiddenimports += collect_submodules('tqdm')
hiddenimports += collect_submodules('psutil')

# Native libraries for onnxruntime
extra_binaries = []
try:
    extra_binaries += collect_dynamic_libs('onnxruntime')
except Exception:
    pass


a = Analysis(
    ['__main__.py'],
    pathex=['.'],
    binaries=extra_binaries,
    datas=[
        ('../catalog', 'catalog'),
        # Bundled embedding model (fetched into backend/models by the build
        # step before PyInstaller runs). Lands at <_MEIPASS>/models/embedding/
        # all-MiniLM-L6-v2/, exactly where embedding_service._resolve_model_dir
        # looks in a frozen bundle.
        ('models/embedding/all-MiniLM-L6-v2', 'models/embedding/all-MiniLM-L6-v2'),
        *collect_data_files('certifi'),
    ],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tornado'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='vesper-backend',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='vesper-backend',
)
