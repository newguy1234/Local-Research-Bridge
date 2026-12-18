' Starts Local Research Bridge without a console window. Runs setup.cmd first if the environment is missing.
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
here = fso.GetParentFolderName(WScript.ScriptFullName)
sh.CurrentDirectory = here
If Not fso.FileExists(here & "\.venv\Scripts\pythonw.exe") Then
  sh.Run """" & here & "\setup.cmd""", 1, True
End If
sh.Run """" & here & "\.venv\Scripts\pythonw.exe"" """ & here & "\launcher.py""", 0, False
