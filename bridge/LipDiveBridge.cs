// LipDive 연결 프로그램
// 스카이다이브는 높은 권한으로 실행되어 일반 프로그램의 입력을 받지 않는다.
// 이 프로그램만 관리자 확인(UAC)을 거쳐 실행되며, 할 수 있는 일은 다음뿐이다.
//   status : 스카이다이브 상태 읽기
//   draft  : 입력칸에 글 넣기(보내지 않음)
//   send   : 입력칸에 글을 넣고 보내기
//   clear  : 이 프로그램이 넣은 글 지우기
//   stop   : 스카이다이브 작업 멈추기
// 실행한 본체(부모 프로세스)하고만 통신하고, 본체가 끝나면 함께 끝난다.
// .NET Framework 기본 컴파일러(C# 5) 문법으로 작성.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Pipes;
using System.Runtime.InteropServices;
using System.Security.AccessControl;
using System.Security.Principal;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows.Automation;

static class Native
{
    public delegate bool EnumProc(IntPtr h, IntPtr l);
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc c, IntPtr l);
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint p);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool GetNamedPipeClientProcessId(IntPtr pipe, out uint pid);
    [DllImport("advapi32.dll", SetLastError = true)] static extern bool OpenProcessToken(IntPtr p, uint access, out IntPtr token);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);

    // 실행한 본체의 계정. 관리자 계정이 따로 있는 PC 에서는 이 프로그램의 계정과 다르다.
    public static SecurityIdentifier Owner(Process p)
    {
        IntPtr t;
        if (!OpenProcessToken(p.Handle, 8, out t)) return null;
        try { using (WindowsIdentity w = new WindowsIdentity(t)) return w.User; }
        finally { CloseHandle(t); }
    }

    [StructLayout(LayoutKind.Explicit, Size = 40)]
    public struct INPUT
    {
        [FieldOffset(0)] public uint type;
        [FieldOffset(8)] public ushort vk;
        [FieldOffset(10)] public ushort scan;
        [FieldOffset(12)] public uint flags;
        [FieldOffset(16)] public uint time;
        [FieldOffset(24)] public IntPtr extra;
    }
    [DllImport("user32.dll", SetLastError = true)]
    static extern uint SendInput(uint n, INPUT[] i, int cb);

    static INPUT Key(ushort vk, uint flags)
    {
        INPUT i = new INPUT(); i.type = 1; i.vk = vk; i.flags = flags; return i;
    }
    public static void Chord(params ushort[] vks)
    {
        List<INPUT> a = new List<INPUT>();
        for (int k = 0; k < vks.Length; k++) a.Add(Key(vks[k], 0));
        for (int k = vks.Length - 1; k >= 0; k--) a.Add(Key(vks[k], 2));
        SendInput((uint)a.Count, a.ToArray(), 40);
    }
}

class SkydiveUi
{
#if TESTTARGET
    const string ProcName = "FakeSkydive";
#else
    const string ProcName = "Skydive";
#endif
    string lastDraft = "";

    static bool Trusted(Process p)
    {
#if TESTTARGET
        return true;
#else
        // 이름만 같은 다른 프로그램에 글을 보내지 않도록 설치 위치까지 확인한다.
        try
        {
            string f = p.MainModule.FileName;
            string root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "WindowsApps\\OpenAI.");
            return f.StartsWith(root, StringComparison.OrdinalIgnoreCase);
        }
        catch { return false; }
#endif
    }

    static int FindPid()
    {
        foreach (Process p in Process.GetProcessesByName(ProcName))
            if (Trusted(p)) return p.Id;
        return 0;
    }

    static List<AutomationElement> Roots(int pid)
    {
        List<IntPtr> hs = new List<IntPtr>();
        Native.EnumWindows(delegate(IntPtr h, IntPtr l)
        {
            uint p; Native.GetWindowThreadProcessId(h, out p);
            if (p == pid && Native.IsWindowVisible(h)) hs.Add(h);
            return true;
        }, IntPtr.Zero);
        List<AutomationElement> r = new List<AutomationElement>();
        foreach (IntPtr h in hs) { try { r.Add(AutomationElement.FromHandle(h)); } catch { } }
        return r;
    }

    static AutomationElement Find(int pid, string id)
    {
        PropertyCondition c = new PropertyCondition(AutomationElement.AutomationIdProperty, id);
        foreach (AutomationElement r in Roots(pid))
        {
            try
            {
                AutomationElement e = r.FindFirst(TreeScope.Descendants, c);
                if (e != null && !e.Current.IsOffscreen) return e;
            }
            catch { }
        }
        return null;
    }

    static bool Invoke(AutomationElement e)
    {
        object p;
        if (e == null || !e.TryGetCurrentPattern(InvokePattern.Pattern, out p)) return false;
        ((InvokePattern)p).Invoke();
        return true;
    }

    static string Value(AutomationElement e)
    {
        object p;
        if (e.TryGetCurrentPattern(ValuePattern.Pattern, out p)) return ((ValuePattern)p).Current.Value ?? "";
        if (e.TryGetCurrentPattern(TextPattern.Pattern, out p)) return ((TextPattern)p).DocumentRange.GetText(-1) ?? "";
        return "";
    }

    static AutomationElement WaitFor(int pid, string id, int ms)
    {
        Stopwatch sw = Stopwatch.StartNew();
        do
        {
            AutomationElement e = Find(pid, id);
            if (e != null) return e;
            Thread.Sleep(40);
        } while (sw.ElapsedMilliseconds < ms);
        return null;
    }

    static AutomationElement OpenComposer(int pid)
    {
        AutomationElement t = Find(pid, "TaskText");
        if (t != null) return t;
        if (Invoke(Find(pid, "Rest"))) t = WaitFor(pid, "TaskText", 900);
        if (t != null) return t;
        Native.Chord(0x11, 0x10, 0x20); // 스카이다이브 기본 단축키 Ctrl+Shift+Space
        return WaitFor(pid, "TaskText", 2000);
    }

    public Dictionary<string, object> Status()
    {
        Dictionary<string, object> d = new Dictionary<string, object>();
        int pid = FindPid();
        d["running"] = pid != 0;
        if (pid == 0) { d["ok"] = true; return d; }
        AutomationElement t = Find(pid, "TaskText");
        d["ok"] = true;
        d["composer"] = t != null;
        d["draft"] = t != null && Value(t).Trim().Length > 0;
        d["working"] = Find(pid, "Stop") != null;
        return d;
    }

    // 진단용: 요소의 이름표만 보여 준다. 입력칸 내용은 싣지 않는다.
    public Dictionary<string, object> Tree()
    {
        Dictionary<string, object> d = new Dictionary<string, object>();
        List<string> o = new List<string>();
        int pid = FindPid();
        if (pid != 0)
            foreach (AutomationElement r in Roots(pid))
                foreach (AutomationElement e in r.FindAll(TreeScope.Descendants, Condition.TrueCondition))
                {
                    try { o.Add(e.Current.ControlType.ProgrammaticName + " " + e.Current.AutomationId + " off=" + e.Current.IsOffscreen); }
                    catch { }
                }
        d["ok"] = pid != 0; d["elements"] = o;
        return d;
    }

    static Dictionary<string, object> Fail(string why)
    {
        Dictionary<string, object> d = new Dictionary<string, object>();
        d["ok"] = false; d["error"] = why; return d;
    }

    public Dictionary<string, object> Put(string text, bool send)
    {
        text = (text ?? "").Replace("\r", " ").Replace("\n", " ").Trim();
        if (text.Length == 0) return Fail("empty");
        if (text.Length > 1000) return Fail("too_long");
        int pid = FindPid();
        if (pid == 0) return Fail("not_running");
        AutomationElement t = OpenComposer(pid);
        if (t == null) return Fail("no_composer");
        string now = Value(t).Trim();
        // 사용자가 직접 쓰던 글은 덮어쓰지 않는다.
        if (now.Length > 0 && now != lastDraft) return Fail("user_draft");
        object p;
        if (!t.TryGetCurrentPattern(ValuePattern.Pattern, out p)) return Fail("no_value_pattern");
        ((ValuePattern)p).SetValue(text);
        Stopwatch sw = Stopwatch.StartNew();
        while (Value(t).Trim() != text)
        {
            if (sw.ElapsedMilliseconds > 1000) return Fail("not_written");
            Thread.Sleep(15);
        }
        lastDraft = text;
        Dictionary<string, object> d = new Dictionary<string, object>();
        d["ok"] = true;
        if (!send) { d["state"] = "draft"; return d; }

        try { t.SetFocus(); } catch { }
        sw.Restart();
        while (true)
        {
            uint fg; Native.GetWindowThreadProcessId(Native.GetForegroundWindow(), out fg);
            bool focused = false;
            try { focused = t.Current.HasKeyboardFocus; } catch { }
            if (fg == pid && focused) break;
            if (sw.ElapsedMilliseconds > 1200) return Fail("no_focus"); // 다른 창에 Enter 가 들어가지 않게 여기서 멈춘다.
            Thread.Sleep(20);
        }
        Native.Chord(0x0D);
        sw.Restart();
        while (sw.ElapsedMilliseconds < 2500)
        {
            AutomationElement n = Find(pid, "TaskText");
            if (n == null || Value(n).Trim() != text) { lastDraft = ""; d["state"] = "sent"; return d; }
            Thread.Sleep(30);
        }
        return Fail("not_sent");
    }

    public Dictionary<string, object> Clear()
    {
        Dictionary<string, object> d = new Dictionary<string, object>(); d["ok"] = true;
        int pid = FindPid();
        AutomationElement t = pid == 0 ? null : Find(pid, "TaskText");
        object p;
        if (t != null && lastDraft.Length > 0 && Value(t).Trim() == lastDraft && t.TryGetCurrentPattern(ValuePattern.Pattern, out p))
            ((ValuePattern)p).SetValue("");
        lastDraft = "";
        return d;
    }

    public Dictionary<string, object> Stop()
    {
        int pid = FindPid();
        if (pid == 0) return Fail("not_running");
        Dictionary<string, object> d = new Dictionary<string, object>();
        bool hit = Invoke(Find(pid, "Stop"));
        d["ok"] = true; d["state"] = hit ? "stopped" : "idle";
        return d;
    }
}

static class Program
{
    static string Arg(string[] a, string k)
    {
        for (int i = 0; i + 1 < a.Length; i++) if (a[i] == k) return a[i + 1];
        return null;
    }

    static int Main(string[] args)
    {
        string name = Arg(args, "--pipe");
        int parent;
        if (name == null || !int.TryParse(Arg(args, "--parent"), out parent)) return 2;
        Process owner;
        try { owner = Process.GetProcessById(parent); } catch { return 3; }
        Thread watch = new Thread(delegate() { owner.WaitForExit(); Environment.Exit(0); });
        watch.IsBackground = true; watch.Start();
        Native.SetProcessDPIAware();

        PipeSecurity sec = new PipeSecurity();
        sec.SetAccessRuleProtection(true, false);
        sec.AddAccessRule(new PipeAccessRule(WindowsIdentity.GetCurrent().User, PipeAccessRights.FullControl, AccessControlType.Allow));
        SecurityIdentifier who = Native.Owner(owner);
        if (who != null && who != WindowsIdentity.GetCurrent().User)
            sec.AddAccessRule(new PipeAccessRule(who, PipeAccessRights.ReadWrite, AccessControlType.Allow));
        SkydiveUi ui = new SkydiveUi();
        JavaScriptSerializer js = new JavaScriptSerializer();
        using (NamedPipeServerStream s = new NamedPipeServerStream(name, PipeDirection.InOut, 1,
            PipeTransmissionMode.Byte, PipeOptions.None, 65536, 65536, sec))
        {
            s.WaitForConnection();
            uint cpid;
            if (!Native.GetNamedPipeClientProcessId(s.SafePipeHandle.DangerousGetHandle(), out cpid) || cpid != parent) return 4;
            StreamReader r = new StreamReader(s, new UTF8Encoding(false));
            StreamWriter w = new StreamWriter(s, new UTF8Encoding(false)); w.AutoFlush = true;
            string line;
            while ((line = r.ReadLine()) != null)
            {
                Dictionary<string, object> res;
                object id = null;
                Stopwatch sw = Stopwatch.StartNew();
                try
                {
                    Dictionary<string, object> q = js.Deserialize<Dictionary<string, object>>(line);
                    q.TryGetValue("id", out id);
                    string op = q["op"] as string;
                    string text = q.ContainsKey("text") ? q["text"] as string : null;
                    if (op == "status") res = ui.Status();
                    else if (op == "draft") res = ui.Put(text, false);
                    else if (op == "send") res = ui.Put(text, true);
                    else if (op == "clear") res = ui.Clear();
                    else if (op == "stop") res = ui.Stop();
                    else if (op == "tree") res = ui.Tree();
                    else { res = new Dictionary<string, object>(); res["ok"] = false; res["error"] = "unknown_op"; }
                }
                catch (Exception e)
                {
                    res = new Dictionary<string, object>(); res["ok"] = false; res["error"] = e.GetType().Name + ": " + e.Message;
                }
                res["id"] = id; res["ms"] = sw.ElapsedMilliseconds;
                w.WriteLine(js.Serialize(res));
            }
        }
        return 0;
    }
}
