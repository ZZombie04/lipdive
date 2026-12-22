"""설치 파일 만들기: python installer/build.py

연결 프로그램과 설치 프로그램은 Windows 에 들어 있는 .NET Framework 컴파일러로 만든다.
"""
import hashlib, re, shutil, subprocess, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NET = Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319")
UV = ("https://github.com/astral-sh/uv/releases/download/0.13.1/uv-x86_64-pc-windows-msvc.zip",
      "3b2661a463a5baea7f5076ea2b25ab71d77f36a6c0d809e5350651792f80a672")
MODEL_SHA = "f41d742380af11b72f9cafe178cd59d0a9016c02f5a976145f5f7595d44326a5"
MODEL_SIZE = 304202492
FILES = ["lipdive/*.py", "assets/lipdive.ico", "assets/down.png", "assets/check.png", "bridge/LipDiveBridge.exe", "bridge/LipDiveBridge.cs", "bridge/LipDiveScreen.exe", "bridge/LipDiveScreen.cs",
         "commands.json", "words.json",
         "requirements.lock", "LICENSE", "NOTICE.md"]


def csc(out: Path, src: Path, *extra):
    out.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([str(NET / "csc.exe"), "/nologo", "/optimize+", "/platform:x64", "/codepage:65001", f"/out:{out}", *extra, str(src)],
                       capture_output=True, text=True, encoding="cp949", errors="replace")
    if r.returncode:
        sys.exit(r.stdout + r.stderr)


def bridge(out=ROOT / "bridge" / "LipDiveBridge.exe", *extra):
    wpf = NET / "WPF"
    refs = [f"/r:{wpf / n}" for n in ("UIAutomationClient.dll", "UIAutomationTypes.dll", "WindowsBase.dll")]
    csc(out, ROOT / "bridge" / "LipDiveBridge.cs", "/target:winexe", *refs, "/r:System.Web.Extensions.dll", "/r:System.Core.dll", *extra)
    csc(ROOT / "bridge" / "LipDiveScreen.exe", ROOT / "bridge" / "LipDiveScreen.cs", "/target:exe", *refs, "/r:System.Core.dll")


def test_tools():
    b = ROOT / "tests" / "_bin"
    bridge(b / "TestBridge.exe", "/define:TESTTARGET")
    wpf = [f"/r:{NET / 'WPF' / n}" for n in ("PresentationFramework.dll", "PresentationCore.dll", "WindowsBase.dll")]
    csc(b / "FakeSkydive.exe", ROOT / "tests" / "FakeSkydive.cs", "/target:winexe", *wpf, "/r:System.Xaml.dll")


def main():
    ver = re.search(r'"([\d.]+)"', (ROOT / "lipdive" / "__init__.py").read_text("utf-8")).group(1)
    build, dist = ROOT / "installer" / "_build", ROOT / "dist"
    shutil.rmtree(build, ignore_errors=True)
    build.mkdir(parents=True)
    dist.mkdir(exist_ok=True)
    bridge()
    pay = build / "payload.zip"
    with zipfile.ZipFile(pay, "w", zipfile.ZIP_DEFLATED) as z:
        for pat in FILES:
            hit = sorted(ROOT.glob(pat))
            if not hit:
                sys.exit("없음: " + pat)
            for f in hit:
                z.write(f, f.relative_to(ROOT).as_posix())
    src = (ROOT / "installer" / "Setup.cs").read_text("utf-8")
    for k, v in {"VERSION": ver, "UV_URL": UV[0], "UV_SHA": UV[1], "MODEL_SHA": MODEL_SHA}.items():
        src = src.replace(f"@{k}@", v)
    cs = build / "Setup.cs"
    cs.write_text(src, "utf-8")
    manifest = build / "app.manifest"
    template = (ROOT / "installer" / "app.manifest").read_text("utf-8")
    manifest.write_text(template.replace("@VERSION@", ver), "utf-8")
    exe = dist / "LipDive-Setup.exe"
    csc(exe, cs, "/target:winexe", f"/win32icon:{ROOT / 'assets' / 'lipdive.ico'}", f"/win32manifest:{manifest}",
        f"/resource:{pay},payload.zip", "/r:System.Windows.Forms.dll", "/r:System.Drawing.dll", "/r:System.Management.dll",
        "/r:System.IO.Compression.dll", "/r:System.IO.Compression.FileSystem.dll", "/r:Microsoft.CSharp.dll")
    h = hashlib.sha256(exe.read_bytes()).hexdigest()
    (dist / "SHA256SUMS.txt").write_text(f"{h}  {exe.name}\n", "utf-8")
    print(exe, exe.stat().st_size, h)


if __name__ == "__main__":
    test_tools() if "--test" in sys.argv else main()
