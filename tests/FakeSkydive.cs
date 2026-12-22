// 연결 프로그램 시험용 가짜 입력창. 스카이다이브와 같은 요소 이름(Rest, TaskText, Stop)을 쓴다.
// Rest 를 누르면 입력칸이 열리고, Enter 를 누르면 받은 글을 파일에 한 줄 적은 뒤 Stop 단추가 보인다.
using System;
using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Input;

static class Fake
{
    [STAThread]
    static void Main(string[] a)
    {
        string log = a[0];
        StackPanel root = new StackPanel();
        Button rest = new Button(); rest.Content = "Control computer"; AutomationProperties.SetAutomationId(rest, "Rest");
        TextBox box = new TextBox(); box.Visibility = Visibility.Collapsed; AutomationProperties.SetAutomationId(box, "TaskText");
        Button stop = new Button(); stop.Content = "Stop"; stop.Visibility = Visibility.Collapsed; AutomationProperties.SetAutomationId(stop, "Stop");
        root.Children.Add(rest); root.Children.Add(box); root.Children.Add(stop);
        Action<string> write = delegate(string s) { File.AppendAllText(log, s + "\n", new UTF8Encoding(false)); };
        rest.Click += delegate { box.Visibility = Visibility.Visible; box.Focus(); };
        stop.Click += delegate { write("STOP"); stop.Visibility = Visibility.Collapsed; };
        box.PreviewKeyDown += delegate(object s, KeyEventArgs e)
        {
            if (e.Key != Key.Enter) return;
            write("SEND " + box.Text); box.Text = ""; stop.Visibility = Visibility.Visible; e.Handled = true;
        };
        Window w = new Window(); w.Title = "FakeSkydive"; w.Width = 360; w.Height = 140; w.Content = root;
        new Application().Run(w);
    }
}
