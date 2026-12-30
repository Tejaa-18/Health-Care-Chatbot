"""Medical Bot desktop app: ``python gui.py``."""

import time
import tkinter as tk
from tkinter import messagebox

from medbot import ChatEngine, __version__
from medbot.engine import MAX_MESSAGE_LENGTH, ModelError, plain_text

FONTS = {
    "Default": ("Verdana", 10),
    "Times": ("Times", 12),
    "Helvetica": ("Helvetica", 11),
    "Fixed width": ("Courier", 11),
}

# window background, field background, text
THEMES = {
    "Default": ("#EEEEEE", "#FFFFFF", "#000000"),
    "Dark": ("#2A2B2D", "#212121", "#FFFFFF"),
    "Grey": ("#444444", "#4F4F4F", "#FFFFFF"),
    "Blue": ("#263B54", "#1C2E44", "#FFFFFF"),
    "Turquoise": ("#003333", "#336666", "#FFFFFF"),
    "Hacker": ("#0F0F0F", "#0F0F0F", "#33FF33"),
}

WELCOME = (
    "Hello! Ask me about any health condition, such as typhoid, diabetes or ringworm. I give "
    "general information, not medical advice. In an emergency, call 112."
)


class ChatWindow:
    def __init__(self, root: tk.Tk, engine: ChatEngine) -> None:
        self.root = root
        self.engine = engine
        root.title("Medical Bot")
        root.geometry("560x620")
        root.minsize(380, 360)
        self._build_menu()

        self.chat_frame = tk.Frame(root, padx=8, pady=8)
        self.input_frame = tk.Frame(root, padx=8)
        self.status = tk.Label(root, anchor="w", padx=8, pady=6)
        # Pack from the bottom up, so the input stays visible in a small window.
        self.status.pack(side=tk.BOTTOM, fill=tk.X)
        self.input_frame.pack(side=tk.BOTTOM, fill=tk.X)
        self.chat_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        scrollbar = tk.Scrollbar(self.chat_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.chat = tk.Text(
            self.chat_frame,
            state=tk.DISABLED,
            wrap=tk.WORD,
            padx=8,
            pady=8,
            width=10,
            height=1,
            yscrollcommand=scrollbar.set,
        )
        self.chat.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.chat.yview)

        self.entry = tk.Entry(self.input_frame)
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6)
        self.send_button = tk.Button(self.input_frame, text="Send", width=8, command=self.send)
        self.send_button.pack(side=tk.LEFT, padx=(8, 0), ipady=3)
        self.entry.bind("<Return>", self.send)
        self.entry.focus_set()

        self.set_font("Default")
        self.set_theme("Default")
        self.clear()

    def _build_menu(self) -> None:
        menu = tk.Menu(self.root)
        self.root.config(menu=menu)

        file_menu = tk.Menu(menu, tearoff=0)
        file_menu.add_command(label="New conversation", command=self.clear)
        file_menu.add_command(label="Exit", command=self.root.destroy)
        menu.add_cascade(label="File", menu=file_menu)

        options = tk.Menu(menu, tearoff=0)
        for label, names, action in (
            ("Font", FONTS, self.set_font),
            ("Color theme", THEMES, self.set_theme),
        ):
            submenu = tk.Menu(options, tearoff=0)
            for name in names:
                submenu.add_command(label=name, command=lambda n=name, a=action: a(n))
            options.add_cascade(label=label, menu=submenu)
        menu.add_cascade(label="Options", menu=options)

        help_menu = tk.Menu(menu, tearoff=0)
        help_menu.add_command(label="About Medical Bot", command=self.show_about)
        menu.add_cascade(label="Help", menu=help_menu)

    def show_about(self) -> None:
        messagebox.showinfo(
            "About Medical Bot",
            f"Medical Bot {__version__}\n\n"
            "General health information, not medical advice.\n\n"
            "Created by Samarth Kumar Pal, Rakesh Kumar, Amber Kakkar and Akash Upadhyay.",
        )

    def set_font(self, name: str) -> None:
        self.chat.config(font=FONTS[name])
        self.entry.config(font=FONTS[name])

    def set_theme(self, name: str) -> None:
        window, field, text = THEMES[name]
        for widget in (self.root, self.chat_frame, self.input_frame):
            widget.config(bg=window)
        self.status.config(bg=window, fg=text)
        self.chat.config(bg=field, fg=text)
        self.entry.config(bg=field, fg=text, insertbackground=text)
        self.send_button.config(bg=field, fg=text, activebackground=window, activeforeground=text)

    def write(self, text: str) -> None:
        self.chat.config(state=tk.NORMAL)
        self.chat.insert(tk.END, text + "\n\n")
        self.chat.config(state=tk.DISABLED)
        self.chat.see(tk.END)

    def clear(self) -> None:
        self.chat.config(state=tk.NORMAL)
        self.chat.delete("1.0", tk.END)
        self.chat.config(state=tk.DISABLED)
        self.status.config(text="No messages sent")
        self.write(f"Medical Bot: {WELCOME}")

    def send(self, _event: object = None) -> None:
        message = self.entry.get().strip()[:MAX_MESSAGE_LENGTH]
        if not message:
            return
        self.entry.delete(0, tk.END)
        self.write(f"You: {message}")
        reply = self.engine.respond(message)
        sources = "".join(f"\nMore information: {title}, {url}" for title, url in reply.sources)
        self.write(f"Medical Bot: {plain_text(reply)}{sources}")
        self.status.config(text=time.strftime("Last message sent %d %B %Y at %I:%M %p"))


def main() -> None:
    root = tk.Tk()
    root.withdraw()
    try:
        engine = ChatEngine.load()
    except ModelError as error:
        messagebox.showerror("Medical Bot can't start", str(error))
        root.destroy()
        return
    ChatWindow(root, engine)
    root.deiconify()
    root.mainloop()


if __name__ == "__main__":
    main()
