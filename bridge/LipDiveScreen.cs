// LipDive 화면 이름 읽기. 앞에 있는 창에 보이는 단추·메뉴·링크의 이름만 알려 준다.
// 관리자 권한 없이 돌고, 누르거나 쓰는 기능이 없으며, 저장하거나 인터넷으로 보내지 않는다.
// 한 줄을 받을 때마다 이름을 탭으로 이어 한 줄로 답한다. 부모 프로그램이 끝나면 함께 끝난다.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Automation;

static class Screen
{
    [DllImport("user32.dll")] static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] static extern IntPtr GetWindow(IntPtr h, uint cmd);
    [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr h);
    [DllImport("user32.dll")] static extern bool IsIconic(IntPtr h);
    [DllImport("user32.dll")] static extern int GetWindowTextLength(IntPtr h);
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
    [DllImport("dwmapi.dll")] static extern int DwmGetWindowAttribute(IntPtr h, int a, out int v, int size);

    const int Limit = 240, Wait = 1800;

    // 맨 앞에서부터, LipDive 자신을 뺀 첫 번째 진짜 창
    static IntPtr Front(uint mine)
    {
        IntPtr h = GetForegroundWindow();
        for (int i = 0; h != IntPtr.Zero && i < 200; i++, h = GetWindow(h, 2))
        {
            uint pid; int cloaked = 0;
            GetWindowThreadProcessId(h, out pid);
            if (pid == mine || !IsWindowVisible(h) || IsIconic(h) || GetWindowTextLength(h) == 0) continue;
            DwmGetWindowAttribute(h, 14, out cloaked, 4);
            if (cloaked == 0) return h;
        }
        return IntPtr.Zero;
    }

    static List<string> Names(IntPtr h)
    {
        var kinds = new[] { ControlType.Button, ControlType.MenuItem, ControlType.Hyperlink, ControlType.TabItem, ControlType.ListItem, ControlType.TreeItem,
                            ControlType.CheckBox, ControlType.RadioButton, ControlType.Edit, ControlType.ComboBox, ControlType.SplitButton };
        var any = new List<Condition>();
        foreach (var k in kinds) any.Add(new PropertyCondition(AutomationElement.ControlTypeProperty, k));
        var want = new AndCondition(new PropertyCondition(AutomationElement.IsOffscreenProperty, false), new OrCondition(any.ToArray()));
        var cache = new CacheRequest { AutomationElementMode = AutomationElementMode.None };
        cache.Add(AutomationElement.NameProperty);
        var names = new List<string>(); var seen = new HashSet<string>();
        var root = AutomationElement.FromHandle(h);
        using (cache.Activate())
            foreach (AutomationElement e in root.FindAll(TreeScope.Descendants, want))
            {
                string n = (e.Cached.Name ?? "").Replace('\t', ' ').Replace('\r', ' ').Replace('\n', ' ').Trim();
                if (n.Length > 0 && n.Length <= 60 && seen.Add(n)) names.Add(n);
                if (names.Count >= Limit) break;
            }
        return names;
    }

    static void Main(string[] a)
    {
        uint mine = a.Length > 0 ? uint.Parse(a[0]) : 0;
        IntPtr only = a.Length > 1 ? new IntPtr(long.Parse(a[1])) : IntPtr.Zero;      // 시험할 때 창을 정해 준다.
        var input = new System.IO.StreamReader(Console.OpenStandardInput(), new UTF8Encoding(false));
        var output = new System.IO.StreamWriter(Console.OpenStandardOutput(), new UTF8Encoding(false)) { AutoFlush = true };
        Thread t = null;
        while (input.ReadLine() != null)
        {
            if (t != null && t.IsAlive) { output.WriteLine(""); continue; }       // 앞서 읽던 느린 창이 아직 안 끝났다.
            List<string> got = null;
            t = new Thread(() => { try { IntPtr h = only != IntPtr.Zero ? only : Front(mine); if (h != IntPtr.Zero) got = Names(h); } catch (Exception) { } }) { IsBackground = true };
            t.Start();
            t.Join(Wait);                      // 느린 창은 기다리지 않는다.
            output.WriteLine(got == null ? "" : string.Join("\t", got.ToArray()));
        }
    }
}
