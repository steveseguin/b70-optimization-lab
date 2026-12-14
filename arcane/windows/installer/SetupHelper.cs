// Built with the Windows .NET Framework compiler. Never runs inside the engine.
using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using Microsoft.Win32;

internal static class SetupHelper {
    const string Repo = "steveseguin/b70-optimization-lab";
#if SMOKE
    const string EnvironmentKey = @"Software\ArcaneSetupSmoke\Environment";
#else
    const string EnvironmentKey = @"Environment";
#endif
    static readonly string Folder = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');

    static bool SameFolder(string item) {
        return string.Equals(Environment.ExpandEnvironmentVariables(item.Trim().Trim('"')).TrimEnd('\\'),
                             Folder, StringComparison.OrdinalIgnoreCase);
    }

    // NSIS strings can truncate a long PATH. Preserve unrelated entries and raw %variables%.
    static void SetPath(string key, bool enable) {
        using (var state = Registry.CurrentUser.CreateSubKey(key))
        using (var env = Registry.CurrentUser.CreateSubKey(EnvironmentKey)) {
            var raw = (string)env.GetValue("Path", null, RegistryValueOptions.DoNotExpandEnvironmentNames);
            var parts = (raw ?? "").Split(';').ToList();
            int owned = (int)state.GetValue("PathOwned", 0);
            int index = enable ? parts.FindLastIndex(SameFolder) : -1;
            var kind = raw == null ? RegistryValueKind.ExpandString : env.GetValueKind("Path");
            if (enable && index < 0) {
                string next = string.IsNullOrEmpty(raw) ? Folder : raw + ";" + Folder;
                if (next.Length >= 32767) throw new InvalidOperationException("User PATH is too long.");
                env.SetValue("Path", next, kind);
                state.SetValue("PathOwned", raw == null ? 2 : 1);
                state.SetValue("PathAddedEntry", Folder, RegistryValueKind.String);
            } else if (!enable && owned != 0) {
                // Older installs recorded only PathOwned. Never guess between duplicate entries.
                string added = state.GetValue("PathAddedEntry", Folder) as string ?? Folder;
                var matches = Enumerable.Range(0, parts.Count)
                    .Where(i => string.Equals(parts[i], added, StringComparison.Ordinal)).ToList();
                if (matches.Count == 1) {
                    parts.RemoveAt(matches[0]);
                    if (owned == 2 && parts.Count == 0) env.DeleteValue("Path");
                    else env.SetValue("Path", string.Join(";", parts), kind);
                }
                state.DeleteValue("PathOwned", false);
                state.DeleteValue("PathAddedEntry", false);
            }
        }
    }

    public class Asset { public string name { get; set; } }
    public class Release {
        public bool draft { get; set; }
        public bool prerelease { get; set; }
        public Asset[] assets { get; set; }
    }

    internal static Version Latest(string json, string target, Version current) {
        string prefix = "Arcane-Setup-x64-" + target + "-";
        var parser = new JavaScriptSerializer { MaxJsonLength = 16000000 };
        foreach (var release in parser.Deserialize<Release[]>(json)) {
            if (release.draft || release.prerelease || release.assets == null) continue;
            foreach (var asset in release.assets) {
                var name = asset.name;
                if (name == null || !name.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)
                    || !name.EndsWith(".exe", StringComparison.OrdinalIgnoreCase)) continue;
                Version version;
                if (Version.TryParse(name.Substring(prefix.Length, name.Length - prefix.Length - 4), out version)
                    && version.Build >= 0 && version.Revision < 0 && version > current) current = version;
            }
        }
        return current;
    }

    static void Check(string target, Version installed) {
        var request = (HttpWebRequest)WebRequest.Create("https://api.github.com/repos/" + Repo + "/releases?per_page=100");
        request.UserAgent = "Arcane-Windows-Update-Check";
        request.Timeout = request.ReadWriteTimeout = 10000;
        ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
        Version latest;
        using (var response = request.GetResponse())
        using (var reader = new StreamReader(response.GetResponseStream()))
            latest = Latest(reader.ReadToEnd(), target, installed);
        if (latest > installed && MessageBox.Show(
            "Arcane " + latest + " for " + target + " is available. Open the GitHub releases page?",
            "Arcane update", MessageBoxButtons.YesNo, MessageBoxIcon.Information) == DialogResult.Yes)
            Process.Start("https://github.com/" + Repo + "/releases");
    }

    [STAThread]
    static int Main(string[] args) {
        if (args.Length != 3) return 1;
        try {
            if (args[0] == "path") SetPath(args[1], args[2] == "1");
            else if (args[0] == "check") Check(args[1], new Version(args[2]));
            else return 1;
            return 0;
        } catch (Exception) {
            // A network or parsing failure must never interrupt sign-in.
            return 1;
        }
    }
}
