import sys, os, io
sys.path.insert(0, os.getcwd())
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import chat
# usage: python v4probe.py v2 v3 v4 [brain_v4_stepN.pt ...]
qs = ["Fact: The tallest mountain on Planet Vorn is Mount Kesh.\nWhat is the tallest mountain on Planet Vorn?",
      "Fact: The tower at Brindlewood is 340 meters high.\nhow high is the tower?",
      "Zorvania is a country. Its capital is Melkor. What is the capital of Zorvania?",
      "Alex is 190 cm tall. James is 170 cm tall. Who is taller?",
      "Maya is 190 cm tall. Ruth is 170 cm tall. Who is taller?",
      "Repeat this: the blue fox jumps over Kelvara.",
      "What is 12+25?", "what's 7 times 8", "2, 4, 6, 8, 10. What comes next?",
      "hey", "hey bro how's your day going?", "fuck you", "you're useless", "chatgpt",
      "scp 173", "What is SCP-096?", "Who am I?", "Who are you?", "What is the capital of France?"]
for arg in sys.argv[1:]:
    b = chat.Brain(arg) if arg.endswith(".pt") else chat.Brain(version=arg)
    b.temperature = 0; b.memory = []     # clean test: no saved memories mixed in
    for tools in (False, True):
        b.use_lookup = tools; b.use_calculator = tools
        print(f"\n===== {arg}  tools={'ON' if tools else 'OFF'}  temp 0 =====")
        for q in qs:
            b.history = []
            print(f"  {q.replace(chr(10),' | ')[:72]}\n      -> {b.reply(q)[0][:120]!r}")
