"""Interactive Windows launcher and scheduled job."""
from pathlib import Path
import subprocess
import sys
from nanochat.releases import active_model, home


def invoke(module, *args):
    try:
        subprocess.run([sys.executable, "-X", "faulthandler", "-m", "scripts." + module, *args], check=True)
    except subprocess.CalledProcessError as exc:
        if module == "server" and (exc.returncode & 0xffffffff) == 0xc0000005:
            print("Native Windows access violation (0xC0000005). Check", home() / "server-fault.log",
                  "and the faulting module in Windows Event Viewer.", file=sys.stderr)
            raise SystemExit(1) from None
        raise


def schedule():
    script = Path(__file__).resolve().parent / "schedule.ps1"
    subprocess.run(["powershell.exe", "-NoProfile", "-File", str(script), sys.executable], check=True)


def main(args):
    if args and args[0] == "scheduled":
        home().mkdir(parents=True, exist_ok=True)
        with (home() / "daily.log").open("a", encoding="utf8") as log:
            subprocess.run([sys.executable, "-m", "scripts.pc", "daily"],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        return
    if args and args[0] == "schedule":
        return schedule()
    if args and args[0] == "memory":
        return invoke("memory", *args[1:])
    if args and args[0] == "bench":
        return invoke("server_bench", *args[1:])
    if args and args[0] not in ("daily", "chat", "serve"):
        return invoke("learn", *args)
    if args and args[0] == "serve":
        return invoke("server", "--auto-device", *args[1:])
    # Probe in a short-lived process so the menu never retains another torch runtime.
    probe = subprocess.run([sys.executable, "-c", "import torch; print(int(torch.cuda.is_available()))"],
                           stdout=subprocess.PIPE, text=True, check=True)
    flags = ["--4bit"] if probe.stdout.strip() == "1" else []
    if args:
        return invoke("chat_cli" if args[0] == "chat" else "learn",
                      *([] if args[0] == "chat" else ["daily"]), *args[1:],
                      *([] if "--4bit" in args else flags))
    invoke("learn", "status")
    while True:
        print("\nActive model", active_model(), "(CUDA 4-bit)" if flags else "(CPU)")
        print("1 Chat    2 Switch model    3 Train and evaluate    4 Roll back")
        print("5 Set teacher    6 Schedule daily training    7 Status    8 Start API server    9 Review memory    0 Exit")
        choice = input("Choose > ").strip()
        try:
            if choice == "0":
                return
            if choice == "1":
                invoke("chat_cli", *flags)
            elif choice == "2":
                invoke("learn", "use", input("Hugging Face model ID or directory > "))
            elif choice == "3":
                invoke("learn", "daily", *flags)
            elif choice == "4":
                invoke("learn", "rollback")
            elif choice == "5":
                print("Enabling a teacher sends inbox TXT documents to the configured API.")
                invoke("learn", "teacher", input("Teacher model ID or off > "))
            elif choice == "6":
                schedule()
            elif choice == "7":
                invoke("learn", "status")
            elif choice == "8":
                invoke("server", "--auto-device")
            elif choice == "9":
                invoke("memory")
                action = input("approve, correct, forget or Enter to return > ").strip()
                if action in ("approve", "correct", "forget"):
                    row = input("ID > ").strip()
                    invoke("memory", action, row, *([input("Answer > ")] if action == "correct" else []))
        except subprocess.CalledProcessError:
            print("Command failed. Check the message above.")


if __name__ == "__main__":
    main(sys.argv[1:])
