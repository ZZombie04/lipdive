// LipDive 설치 프로그램. Windows 에 기본으로 있는 .NET Framework 만 쓴다(C# 5 문법).
//   LipDive-Setup.exe               화면을 보며 설치
//   LipDive-Setup.exe /S [/D=폴더]  화면 없이 설치
//   uninstall.exe /U [/S]           제거
// 관리자 권한을 쓰지 않고 사용자 폴더에만 설치한다.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Management;
using System.Net;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("LipDive 설치")]
[assembly: AssemblyProduct("LipDive")]
[assembly: AssemblyVersion("@VERSION@.0")]
[assembly: AssemblyFileVersion("@VERSION@.0")]
[assembly: AssemblyInformationalVersion("@VERSION@")]

static class Cfg
{
    public const string Version = "@VERSION@";
    public const string UvUrl = "@UV_URL@", UvSha = "@UV_SHA@";
    public const string ModelUrl = "https://drive.usercontent.google.com/download?id=1nFLZHVwKgYrds-JJbFDJPlu5DJ1jeubC&export=download&confirm=t";
    public const string ModelPage = "https://github.com/IIP-Sogang/olkavs-avspeech";
    public const string ModelSha = "@MODEL_SHA@";
    public const long ModelSize = 304202492;
    public const string UninstallKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\LipDive";
}

class Installer
{
    public string Dir;
    public Action<int, string> Report = delegate { };
    readonly string log;

    public Installer(string dir)
    {
        Dir = Path.GetFullPath(dir);
        Directory.CreateDirectory(Dir);
        log = Path.Combine(Dir, "install.log");
    }

    string P(params string[] a) { string r = Dir; foreach (string x in a) r = Path.Combine(r, x); return r; }
    void Log(string s) { try { File.AppendAllText(log, DateTime.Now.ToString("HH:mm:ss ") + s + "\r\n", new UTF8Encoding(false)); } catch { } }

    static string Sha(string f)
    {
        using (SHA256 h = SHA256.Create()) using (FileStream s = File.OpenRead(f))
            return BitConverter.ToString(h.ComputeHash(s)).Replace("-", "").ToLowerInvariant();
    }

    void Download(string url, string to, string sha, long size, int from, int until, string what)
    {
        if (File.Exists(to) && Sha(to) == sha) { Log(what + " 이미 있음"); return; }
        Directory.CreateDirectory(Path.GetDirectoryName(to));
        string tmp = to + ".part";
        Exception last = null;
        for (int n = 0; n < 3; n++)
        {
            try
            {
                HttpWebRequest q = (HttpWebRequest)WebRequest.Create(url);
                q.UserAgent = "LipDive-Setup"; q.Timeout = 30000; q.ReadWriteTimeout = 60000;
                using (WebResponse r = q.GetResponse()) using (Stream i = r.GetResponseStream()) using (FileStream o = File.Create(tmp))
                {
                    long total = r.ContentLength > 0 ? r.ContentLength : size, got = 0;
                    byte[] b = new byte[1 << 17]; int k; int shown = -1;
                    while ((k = i.Read(b, 0, b.Length)) > 0)
                    {
                        o.Write(b, 0, k); got += k;
                        int p = from + (int)((until - from) * Math.Min(1.0, (double)got / Math.Max(1, total)));
                        if (p != shown) { shown = p; Report(p, what + "  " + got / 1048576 + " / " + total / 1048576 + "MB"); }
                    }
                }
                string h = Sha(tmp);
                if (h != sha) throw new Exception("받은 파일이 원본과 다릅니다 (" + h.Substring(0, 12) + ")");
                if (File.Exists(to)) File.Delete(to);
                File.Move(tmp, to);
                Log(what + " 받음");
                return;
            }
            catch (Exception e) { last = e; Log(what + " 실패: " + e.Message); Thread.Sleep(2000); }
        }
        throw new Exception(what + "을(를) 받지 못했습니다. " + last.Message);
    }

    int Run(string exe, string args, int at, string what, bool must)
    {
        Log("> " + Path.GetFileName(exe) + " " + args);
        Report(at, what);
        ProcessStartInfo i = new ProcessStartInfo(exe, args);
        i.UseShellExecute = false; i.CreateNoWindow = true; i.WorkingDirectory = args.StartsWith("-m lipdive") ? P("app") : Dir;
        i.RedirectStandardOutput = i.RedirectStandardError = true;
        i.StandardOutputEncoding = i.StandardErrorEncoding = Encoding.UTF8;
        i.EnvironmentVariables["UV_PYTHON_INSTALL_DIR"] = P("runtime", "python");
        i.EnvironmentVariables["UV_PYTHON_PREFERENCE"] = "only-managed";
        i.EnvironmentVariables["UV_NO_CONFIG"] = "1";
        i.EnvironmentVariables["UV_CACHE_DIR"] = P("runtime", "cache");   // 끝나면 지운다.
        i.EnvironmentVariables["VIRTUAL_ENV"] = P("runtime", "venv");
        i.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
        i.EnvironmentVariables.Remove("PYTHONPATH"); i.EnvironmentVariables.Remove("PYTHONHOME");
        StringBuilder tail = new StringBuilder();
        using (Process p = new Process())
        {
            p.StartInfo = i;
            DataReceivedEventHandler h = delegate(object s, DataReceivedEventArgs e)
            {
                if (string.IsNullOrEmpty(e.Data)) return;
                Log("  " + e.Data);
                lock (tail) { tail.AppendLine(e.Data); if (tail.Length > 1200) tail.Remove(0, tail.Length - 1200); }
            };
            p.OutputDataReceived += h; p.ErrorDataReceived += h;
            p.Start(); p.BeginOutputReadLine(); p.BeginErrorReadLine(); p.WaitForExit();
            if (p.ExitCode != 0 && must) throw new Exception(what + " 단계가 실패했습니다.\n" + tail);
            return p.ExitCode;
        }
    }

    public static string Gpu()
    {
        string kind = "cpu";
        try
        {
            using (ManagementObjectSearcher s = new ManagementObjectSearcher("SELECT Name FROM Win32_VideoController"))
                foreach (ManagementObject o in s.Get())
                {
                    string n = (o["Name"] as string ?? "").ToUpperInvariant();
                    if (n.Contains("NVIDIA")) return n.Contains("RTX 50") || n.Contains("RTX PRO") ? "cu130" : "cu126";
                    if (n.Contains("INTEL") && n.Contains("ARC")) kind = "xpu";
                }
        }
        catch { }
        return kind;
    }

    static void Shortcut(string lnk, string exe, string args, string dir, string icon)
    {
        Type t = Type.GetTypeFromProgID("WScript.Shell");
        object sh = Activator.CreateInstance(t);
        object l = t.InvokeMember("CreateShortcut", BindingFlags.InvokeMethod, null, sh, new object[] { lnk });
        Type lt = l.GetType();
        string[,] v = { { "TargetPath", exe }, { "Arguments", args }, { "WorkingDirectory", dir }, { "IconLocation", icon }, { "Description", "LipDive" } };
        for (int i = 0; i < v.GetLength(0); i++) lt.InvokeMember(v[i, 0], BindingFlags.SetProperty, null, l, new object[] { v[i, 1] });
        lt.InvokeMember("Save", BindingFlags.InvokeMethod, null, l, null);
    }

    public static string StartLink { get { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), "LipDive.lnk"); } }
    public static string DeskLink { get { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "LipDive.lnk"); } }

    public static void Closed()
    {
        Mutex m;
        if (Mutex.TryOpenExisting("LipDive.Single", out m)) { m.Dispose(); throw new Exception("LipDive 를 끈 뒤 다시 시도해 주세요."); }
    }

    // 연결 폴더(파이썬 버전 폴더에 있다)는 가리키는 곳을 건드리지 않고 연결만 지운다.
    static void Wipe(string d)
    {
        if (!Directory.Exists(d)) return;
        DirectoryInfo i = new DirectoryInfo(d);
        if ((i.Attributes & FileAttributes.ReparsePoint) == 0)
        {
            foreach (DirectoryInfo x in i.GetDirectories()) Wipe(x.FullName);
            foreach (FileInfo f in i.GetFiles()) { if (f.IsReadOnly) f.IsReadOnly = false; f.Delete(); }
        }
        for (int n = 0; ; n++)
        {
            try { Directory.Delete(d, false); return; }
            catch (IOException) { if (n == 20) throw; Thread.Sleep(100); }   // 백신이 잠깐 잡고 있을 때
        }
    }

    public void Install(bool links)
    {
        ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
        Log("LipDive " + Cfg.Version + " 설치 시작 " + Dir);
        if (!Environment.Is64BitOperatingSystem || Environment.OSVersion.Version.Build < 19041) throw new Exception("64비트 Windows 10(2004) 이상에서 쓸 수 있습니다.");
        Closed();
        DriveInfo dr = new DriveInfo(Path.GetPathRoot(Dir));
        if (dr.AvailableFreeSpace < 8L << 30) throw new Exception("디스크 여유 공간이 8GB 이상 필요합니다.");

        Report(2, "파일 풀기");
        string fresh = P("app.new");
        Wipe(fresh);
        using (Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream("payload.zip"))
        using (ZipArchive z = new ZipArchive(s, ZipArchiveMode.Read)) z.ExtractToDirectory(fresh);
        File.WriteAllText(Path.Combine(fresh, ".installed"), Cfg.Version);
        Wipe(P("app"));
        Directory.Move(fresh, P("app"));

        string uvzip = P("runtime", "uv.zip"), uv = P("runtime", "uv.exe");
        Download(Cfg.UvUrl, uvzip, Cfg.UvSha, 25L << 20, 4, 8, "설치 도구");
        using (ZipArchive z = ZipFile.OpenRead(uvzip))
            foreach (ZipArchiveEntry e in z.Entries) if (e.Name == "uv.exe") e.ExtractToFile(uv, true);

        string py = P("runtime", "venv", "Scripts", "python.exe");
        Run(uv, "python install 3.12", 10, "파이썬 준비", true);
        Run(uv, "venv --python 3.12 --allow-existing \"" + P("runtime", "venv") + "\"", 16, "파이썬 준비", true);
        string gpu = Gpu();
        Log("가속 방식 " + gpu);
        Torch(uv, py, gpu);
        Run(uv, "pip install --python \"" + py + "\" --require-hashes -r \"" + P("app", "requirements.lock") + "\"", 55, "구성 요소 설치", true);
        Download(Cfg.ModelUrl, P("models", "olkavs", "multiview_lip.pt"), Cfg.ModelSha, Cfg.ModelSize, 65, 90, "한국어 입모양 모델");

        if (Run(py, "-m lipdive --check", 93, "동작 확인", false) != 0)
        {
            if (gpu == "cpu") throw new Exception("동작 확인에 실패했습니다. install.log 를 확인해 주세요.");
            Log("가속 장치로 실행하지 못해 CPU 로 바꿈");
            Torch(uv, py, "cpu");
            Run(py, "-m lipdive --check", 95, "동작 확인", true);
        }
        Wipe(P("runtime", "cache"));
        File.Delete(uvzip);
        string self = Assembly.GetExecutingAssembly().Location, un = P("uninstall.exe");
        if (!string.Equals(self, un, StringComparison.OrdinalIgnoreCase)) File.Copy(self, un, true);
        if (links)
        {
            string w = P("runtime", "venv", "Scripts", "pythonw.exe"), ico = P("app", "assets", "lipdive.ico");
            Shortcut(StartLink, w, "-m lipdive", P("app"), ico);
            Shortcut(DeskLink, w, "-m lipdive", P("app"), ico);
            using (RegistryKey k = Registry.CurrentUser.CreateSubKey(Cfg.UninstallKey))
            {
                k.SetValue("DisplayName", "LipDive"); k.SetValue("DisplayVersion", Cfg.Version);
                k.SetValue("Publisher", "AI리치쌤"); k.SetValue("DisplayIcon", ico); k.SetValue("InstallLocation", Dir);
                k.SetValue("UninstallString", "\"" + un + "\" /U"); k.SetValue("NoModify", 1); k.SetValue("NoRepair", 1);
            }
        }
        Log("설치 끝");
        Report(100, "설치 완료");
    }

    void Torch(string uv, string py, string gpu)
    {
        string ver = gpu.StartsWith("cu") ? "2.14.1" : "2.16.0";
        Run(uv, "pip install --python \"" + py + "\" torch==" + ver + "+" + gpu + " --index-url https://download.pytorch.org/whl/" + gpu, 20,
            "인식 엔진 설치 (" + (gpu == "xpu" ? "인텔 GPU" : gpu == "cpu" ? "CPU" : "엔비디아 GPU") + ")", true);
    }

    public void Launch()
    {
        ProcessStartInfo i = new ProcessStartInfo(P("runtime", "venv", "Scripts", "pythonw.exe"), "-m lipdive");
        i.WorkingDirectory = P("app"); i.UseShellExecute = false;
        Process.Start(i);
    }

    // 이 프로그램이 만든 것만 지운다. 연습 녹화(data)는 물어본 뒤에만 지운다.
    public static void Uninstall(string dir, bool data, bool links)
    {
        foreach (string d in new string[] { "app.new", "runtime", "models" }) Wipe(Path.Combine(dir, d));
        if (data) Wipe(Path.Combine(dir, "data"));
        Wipe(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData), "LipDive"));
        foreach (string f in new string[] { "install.log", "log.txt", "commands.json" })
            if (File.Exists(Path.Combine(dir, f)) && (data || f != "commands.json")) File.Delete(Path.Combine(dir, f));
        Wipe(Path.Combine(dir, "app"));   // 설치 표시가 들어 있어 마지막에 지운다. 중간에 멈춰도 다시 제거할 수 있다.
        if (!links) return;
        foreach (string l in new string[] { StartLink, DeskLink }) if (File.Exists(l)) File.Delete(l);
        Registry.CurrentUser.DeleteSubKeyTree(Cfg.UninstallKey, false);
    }
}

class SetupForm : Form
{
    readonly Label title = new Label(), body = new Label(), state = new Label();
    readonly Panel bar = new Panel(), fill = new Panel();
    readonly Button go = new Button();
    readonly LinkLabel src = new LinkLabel();
    readonly string dir;
    bool busy;
    readonly float k = 1;

    int S(int v) { return (int)Math.Round(v * k); }
    void Put(Control c, int x, int y, int w, int h) { c.SetBounds(S(x), S(y), S(w), S(h)); }

    public SetupForm(string dir)
    {
        this.dir = dir;
        AutoScaleMode = AutoScaleMode.None;
        using (Graphics g = Graphics.FromHwnd(IntPtr.Zero)) k = g.DpiX / 96f;   // 화면 배율
        Text = "LipDive " + Cfg.Version + " 설치"; ClientSize = new Size(S(520), S(330)); BackColor = Color.White; ForeColor = Color.FromArgb(20, 38, 65);
        FormBorderStyle = FormBorderStyle.FixedSingle; MaximizeBox = false; StartPosition = FormStartPosition.CenterScreen;
        Font = new Font("맑은 고딕", 10f);
        try { Icon = Icon.ExtractAssociatedIcon(Assembly.GetExecutingAssembly().Location); } catch { }
        title.Text = "LipDive  " + Cfg.Version; title.Font = new Font("맑은 고딕", 24f, FontStyle.Bold); Put(title, 34, 30, 450, 52);
        body.Text = "웹캠으로 한국어 입모양을 읽습니다. 마이크는 쓰지 않습니다.\n\n설치 중에 한국어 모델(290MB)과 프로그램을 내려받습니다.\n인터넷 연결과 여유 공간 8GB가 필요합니다.";
        Put(body, 36, 90, 460, 92);
        src.Text = "한국어 모델 출처 · 서강대 OLKAVS"; Put(src, 36, 184, 350, 26); src.LinkColor = Color.FromArgb(24, 90, 206);
        src.LinkClicked += delegate { Process.Start(Cfg.ModelPage); };
        Put(bar, 36, 226, 448, 6); bar.BackColor = Color.FromArgb(227, 227, 230); bar.Visible = false;
        Put(fill, 0, 0, 0, 6); fill.BackColor = Color.FromArgb(24, 90, 206); bar.Controls.Add(fill);
        Put(state, 36, 242, 448, 24); state.ForeColor = Color.FromArgb(70, 89, 119);
        go.Text = "설치"; Put(go, 364, 274, 120, 38); go.FlatStyle = FlatStyle.Flat; go.FlatAppearance.BorderSize = 0;
        go.BackColor = Color.FromArgb(24, 90, 206); go.ForeColor = Color.White; go.Click += delegate { Begin(); };
        Controls.AddRange(new Control[] { title, body, src, bar, state, go });
        AcceptButton = go;
        FormClosing += delegate(object s, FormClosingEventArgs e)
        {
            if (busy && MessageBox.Show(this, "설치를 그만둘까요?", "LipDive", MessageBoxButtons.YesNo) == DialogResult.No) e.Cancel = true;
        };
    }

    void Begin()
    {
        busy = true; go.Enabled = false; go.Text = "설치 중"; bar.Visible = true;
        Thread t = new Thread(delegate()
        {
            Exception bad = null; Installer it = null;
            try
            {
                it = new Installer(dir);
                it.Report = delegate(int p, string s) { BeginInvoke((Action)delegate { fill.Width = bar.Width * p / 100; state.Text = s; }); };
                it.Install(true);
            }
            catch (Exception e) { bad = e; }
            try
            {
                BeginInvoke((Action)delegate
                {
                    busy = false; go.Enabled = true;
                    if (bad == null)
                    {
                        go.Text = "실행";
                        Button run = new Button(); run.Text = "실행"; run.Bounds = go.Bounds; run.FlatStyle = FlatStyle.Flat; run.FlatAppearance.BorderSize = 0;
                        run.BackColor = go.BackColor; run.ForeColor = go.ForeColor;
                        run.Click += delegate { it.Launch(); Close(); };
                        Controls.Remove(go); Controls.Add(run); AcceptButton = run; run.Focus();
                    }
                    else { go.Text = "다시 시도"; state.Text = "설치하지 못했습니다"; MessageBox.Show(this, bad.Message, "LipDive"); }
                });
            }
            catch { }
        });
        t.IsBackground = true; t.SetApartmentState(ApartmentState.STA); t.Start();
    }
}

static class Program
{
    [STAThread]
    static int Main(string[] a)
    {
        bool silent = false, un = false, links = true;
        string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", "LipDive");
        foreach (string x in a)
        {
            if (x.Equals("/S", StringComparison.OrdinalIgnoreCase)) silent = true;
            else if (x.Equals("/U", StringComparison.OrdinalIgnoreCase)) un = true;
            else if (x.Equals("/NOLINKS", StringComparison.OrdinalIgnoreCase)) links = false;
            else if (x.StartsWith("/D=", StringComparison.OrdinalIgnoreCase)) dir = x.Substring(3).Trim('"');
        }
        Application.EnableVisualStyles();
        if (un) return Remove(silent, links);
        if (!silent) { Application.Run(new SetupForm(dir)); return 0; }
        try { new Installer(dir).Install(links); return 0; }
        catch (Exception e) { File.AppendAllText(Path.Combine(dir, "install.log"), "실패: " + e.Message + "\r\n"); return 1; }
    }

    static int Remove(bool silent, bool links)
    {
        string dir = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
        if (!File.Exists(Path.Combine(dir, "app", ".installed"))) { if (!silent) MessageBox.Show("설치된 LipDive 를 찾지 못했습니다.", "LipDive"); return 2; }
        bool data = false;
        if (!silent)
        {
            if (MessageBox.Show("LipDive 를 제거할까요?", "LipDive", MessageBoxButtons.YesNo) != DialogResult.Yes) return 1;
            data = MessageBox.Show("입모양 연습 녹화도 지울까요?", "LipDive", MessageBoxButtons.YesNo, MessageBoxIcon.None, MessageBoxDefaultButton.Button2) == DialogResult.Yes;
        }
        try { Installer.Closed(); Installer.Uninstall(dir, data, links); }
        catch (Exception e) { if (!silent) MessageBox.Show("LipDive 를 끈 뒤 다시 시도해 주세요.\n" + e.Message, "LipDive"); return 3; }
        // 실행 중인 자기 자신은 바로 지울 수 없어, 끝난 뒤 빈 폴더와 함께 정리한다(비어 있을 때만).
        ProcessStartInfo i = new ProcessStartInfo("cmd.exe", "/c ping -n 3 127.0.0.1 >nul & del \"" + Path.Combine(dir, "uninstall.exe") + "\" & rd \"" + dir + "\"");
        i.CreateNoWindow = true; i.UseShellExecute = false; i.WorkingDirectory = Path.GetTempPath();
        Process.Start(i);
        if (!silent) MessageBox.Show("제거했습니다.", "LipDive");
        return 0;
    }
}
