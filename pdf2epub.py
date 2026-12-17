#!/usr/bin/env python3
"""
pdf2epub — converte PDF em EPUB reflowable, otimizado para Kindle.

Uso (linha de comando):
    python pdf2epub.py livro.pdf
    python pdf2epub.py livro.pdf -o saida.epub --title "Meu Livro" --author "Fulano"
    python pdf2epub.py pasta_com_pdfs/ --outdir epubs/
Interface gráfica (requer customtkinter):
    python pdf2epub.py --gui

Limitação: PDFs escaneados (só imagem) precisam de OCR antes.
    Sugestão: ocrmypdf entrada.pdf entrada_ocr.pdf
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
import threading
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
from ebooklib import epub

log = logging.getLogger("pdf2epub")

PAGE_NUM_RE = re.compile(r"^\s*(?:p[áa]g(?:ina)?\.?\s*)?\d{1,4}\s*$", re.I)
END_PUNCT = tuple('.!?:;"”»)…')
MIN_IMG_PX = 60          # ignora ícones e filetes
CHUNK_PAGES = 15         # tamanho do capítulo quando não há estrutura


# --------------------------------------------------------------------------- #
# Modelo
# --------------------------------------------------------------------------- #
@dataclass
class Item:
    kind: str            # "p", "h" ou "img"
    page: int
    text: str = ""
    level: int = 0       # nível do título (1-3)
    name: str = ""       # nome do arquivo de imagem


@dataclass
class Chapter:
    title: str
    items: list[Item] = field(default_factory=list)


@dataclass
class Options:
    title: str | None = None
    author: str | None = None
    lang: str = "pt"
    cover: bool = True
    images: bool = True


# --------------------------------------------------------------------------- #
# Análise do PDF
# --------------------------------------------------------------------------- #
def _norm(text: str) -> str:
    return re.sub(r"\d+", "#", text.strip().lower())


def body_font_size(doc: fitz.Document) -> float:
    """Tamanho de fonte mais frequente (ponderado por nº de caracteres)."""
    counter: Counter = Counter()
    step = max(1, len(doc) // 30)
    for pno in range(0, len(doc), step):
        for b in doc[pno].get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            for line in b["lines"]:
                for sp in line["spans"]:
                    counter[round(sp["size"], 1)] += len(sp["text"].strip())
    return counter.most_common(1)[0][0] if counter else 11.0


def detect_header_footer(doc: fitz.Document) -> set[str]:
    """Textos que se repetem no topo/rodapé em muitas páginas."""
    counter: Counter = Counter()
    for page in doc:
        h = page.rect.height
        seen = set()
        for b in page.get_text("blocks"):
            x0, y0, x1, y1, text, _, btype = b[:7]
            if btype == 0 and (y1 < h * 0.08 or y0 > h * 0.92):
                seen.add(_norm(text))
        counter.update(seen)
    limit = max(3, int(len(doc) * 0.3))
    return {t for t, c in counter.items() if c >= limit}


def block_text(block: dict) -> tuple[str, float, bool]:
    """Junta as linhas do bloco, corrige hifenização; devolve (texto, tamanho, negrito)."""
    parts: list[str] = []
    sizes: Counter = Counter()
    bold_chars = total_chars = 0
    for line in block["lines"]:
        txt = "".join(sp["text"] for sp in line["spans"]).strip()
        for sp in line["spans"]:
            n = len(sp["text"].strip())
            sizes[round(sp["size"], 1)] += n
            total_chars += n
            if sp["flags"] & 16 or "bold" in sp["font"].lower():
                bold_chars += n
        if not txt:
            continue
        if parts and parts[-1].endswith("-") and txt[:1].islower():
            parts[-1] = parts[-1][:-1] + txt          # des-hifeniza
        else:
            parts.append(txt)
    text = " ".join(parts)
    text = re.sub(r"\s+", " ", text).strip()
    size = sizes.most_common(1)[0][0] if sizes else 0.0
    bold = total_chars > 0 and bold_chars / total_chars > 0.8
    return text, size, bold


def extract(doc: fitz.Document, opts: Options, progress=None):
    body = body_font_size(doc)
    hf = detect_header_footer(doc)
    items: list[Item] = []
    images: dict[str, tuple[bytes, str]] = {}
    total_chars = 0

    for pno, page in enumerate(doc):
        h = page.rect.height
        for b in page.get_text("dict", sort=True)["blocks"]:
            if b["type"] == 0:
                text, size, bold = block_text(b)
                if not text:
                    continue
                y0, y1 = b["bbox"][1], b["bbox"][3]
                in_band = y1 < h * 0.08 or y0 > h * 0.92
                if in_band and (_norm(text) in hf or PAGE_NUM_RE.match(text)):
                    continue
                total_chars += len(text)
                ratio = size / body if body else 1
                if len(text) <= 150 and (ratio >= 1.15 or (bold and ratio >= 1.0 and len(text) <= 80
                                                         and not text.endswith(END_PUNCT))):
                    level = 1 if ratio >= 1.6 else 2 if ratio >= 1.3 else 3
                    items.append(Item("h", pno, text, level=level))
                else:
                    items.append(Item("p", pno, text))
            elif b["type"] == 1 and opts.images:
                ext = (b.get("ext") or "").lower()
                if ext not in ("png", "jpg", "jpeg"):
                    continue
                if b["width"] < MIN_IMG_PX or b["height"] < MIN_IMG_PX:
                    continue
                name = f"img_{len(images) + 1:04d}.{'jpg' if ext == 'jpeg' else ext}"
                images[name] = (b["image"], ext)
                items.append(Item("img", pno, name=name))
        if progress:
            progress((pno + 1) / len(doc) * 0.7)

    if len(doc) and total_chars / len(doc) < 50:
        raise RuntimeError(
            "Pouco texto encontrado: o PDF parece escaneado (imagens). "
            "Rode OCR antes, ex.: ocrmypdf entrada.pdf entrada_ocr.pdf"
        )
    return merge_paragraphs(items), images


def merge_paragraphs(items: list[Item]) -> list[Item]:
    """Une parágrafos quebrados no fim de página/coluna."""
    out: list[Item] = []
    for it in items:
        if (it.kind == "p" and out and out[-1].kind == "p"
                and not out[-1].text.endswith(END_PUNCT) and it.text[:1].islower()):
            out[-1].text += " " + it.text
        else:
            out.append(it)
    return out


# --------------------------------------------------------------------------- #
# Capítulos
# --------------------------------------------------------------------------- #
def build_chapters(doc: fitz.Document, items: list[Item]) -> list[Chapter]:
    toc = [(t, p - 1) for lvl, t, p in doc.get_toc() if lvl == 1 and p >= 1]
    chapters: list[Chapter] = []

    if len(toc) >= 2:                                   # 1) índice do PDF
        toc.sort(key=lambda x: x[1])
        starts = [p for _, p in toc]
        if starts[0] > 0:
            toc.insert(0, ("Início", 0))
            starts.insert(0, 0)
        chapters = [Chapter(t) for t, _ in toc]
        for it in items:
            idx = max(i for i, s in enumerate(starts) if s <= it.page)
            chapters[idx].items.append(it)
    else:                                               # 2) títulos de nível 1
        cur = Chapter("Início")
        for it in items:
            if it.kind == "h" and it.level == 1 and cur.items:
                chapters.append(cur)
                cur = Chapter(it.text)
            elif it.kind == "h" and it.level == 1:
                cur.title = it.text
            cur.items.append(it)
        chapters.append(cur)

        if len(chapters) < 2:                           # 3) blocos de páginas
            chapters = []
            for it in items:
                n = it.page // CHUNK_PAGES
                while len(chapters) <= n:
                    chapters.append(Chapter(f"Parte {len(chapters) + 1}"))
                chapters[n].items.append(it)

    return [c for c in chapters if c.items]


# --------------------------------------------------------------------------- #
# EPUB
# --------------------------------------------------------------------------- #
CSS = """
body { margin: 0; padding: 0; line-height: 1.4; }
h1, h2, h3 { font-weight: bold; margin: 1.2em 0 0.6em; page-break-after: avoid; }
h1 { font-size: 1.6em; text-align: center; }
h2 { font-size: 1.3em; }
h3 { font-size: 1.1em; }
p { margin: 0; text-indent: 1.2em; text-align: justify; }
h1 + p, h2 + p, h3 + p { text-indent: 0; }
div.img { text-align: center; margin: 1em 0; page-break-inside: avoid; }
img { max-width: 100%; height: auto; }
"""


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def chapter_html(ch: Chapter) -> str:
    has_h = any(i.kind == "h" for i in ch.items[:2])
    out = [] if has_h else [f"<h1>{esc(ch.title)}</h1>"]
    for it in ch.items:
        if it.kind == "h":
            out.append(f"<h{it.level}>{esc(it.text)}</h{it.level}>")
        elif it.kind == "p":
            out.append(f"<p>{esc(it.text)}</p>")
        else:
            out.append(f'<div class="img"><img src="images/{it.name}" alt=""/></div>')
    return "\n".join(out)


def convert(pdf_path: Path, out_path: Path, opts: Options, progress=None) -> Path:
    doc = fitz.open(pdf_path)
    if doc.needs_pass:
        raise RuntimeError("PDF protegido por senha.")
    if len(doc) == 0:
        raise RuntimeError("PDF sem páginas.")

    log.info("Lendo %s (%d páginas)", pdf_path.name, len(doc))
    items, images = extract(doc, opts, progress)
    chapters = build_chapters(doc, items)
    log.info("%d capítulos, %d imagens", len(chapters), len(images))

    meta = doc.metadata or {}
    book = epub.EpubBook()
    book.set_identifier(str(uuid.uuid4()))
    book.set_title(opts.title or meta.get("title") or pdf_path.stem)
    book.set_language(opts.lang)
    author = opts.author or meta.get("author")
    if author:
        book.add_author(author)

    if opts.cover:
        pix = doc[0].get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
        book.set_cover("cover.png", pix.tobytes("png"))

    css = epub.EpubItem(uid="style", file_name="style/main.css",
                        media_type="text/css", content=CSS)
    book.add_item(css)

    for name, (data, ext) in images.items():
        mt = "image/png" if ext == "png" else "image/jpeg"
        book.add_item(epub.EpubItem(uid=name, file_name=f"images/{name}",
                                    media_type=mt, content=data))

    spine: list = ["nav"]
    toc = []
    for i, ch in enumerate(chapters, 1):
        c = epub.EpubHtml(title=ch.title, file_name=f"cap_{i:03d}.xhtml", lang=opts.lang)
        c.content = chapter_html(ch)
        c.add_item(css)
        book.add_item(c)
        spine.append(c)
        toc.append(c)

    book.toc = toc
    book.spine = (["cover"] if opts.cover else []) + spine
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    epub.write_epub(str(out_path), book)
    if progress:
        progress(1.0)
    log.info("Gerado: %s", out_path)
    return out_path


# --------------------------------------------------------------------------- #
# CLI / GUI
# --------------------------------------------------------------------------- #
def collect_pdfs(inputs: list[str]) -> list[Path]:
    pdfs: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            pdfs += sorted(p.glob("*.pdf"))
        elif p.suffix.lower() == ".pdf" and p.exists():
            pdfs.append(p)
        else:
            log.warning("Ignorado: %s", raw)
    return pdfs


def run_gui() -> None:
    """Interface gráfica (CustomTkinter): fontes suaves, layout em grade."""
    import subprocess
    import tkinter.font as tkfont
    from tkinter import filedialog, messagebox

    try:
        import customtkinter as ctk
    except ImportError:
        sys.exit("Falta o customtkinter. Instale com: pip install customtkinter")

    ctk.set_appearance_mode("system")
    ctk.set_default_color_theme("blue")

    app = ctk.CTk()
    app.title("PDF → EPUB para Kindle")
    app.geometry("760x600")
    app.minsize(680, 540)

    # Escolhe uma fonte vetorial instalada (evita a fonte bitmap serrilhada do Tk)
    available = set(tkfont.families(app))
    family = next((f for f in ("Noto Sans", "DejaVu Sans", "Liberation Sans", "Cantarell",
                               "Ubuntu", "Inter", "Roboto", "Arial", "Helvetica")
                   if f in available), "sans-serif")

    def F(size: int, weight: str = "normal"):
        return ctk.CTkFont(family=family, size=size, weight=weight)

    muted = ("gray40", "gray65")
    files: list[Path] = []
    state = {"out_dir": None, "last_dir": None, "busy": False}

    app.grid_columnconfigure(0, weight=1)
    app.grid_rowconfigure(1, weight=1)

    # ---- Cabeçalho ------------------------------------------------------- #
    head = ctk.CTkFrame(app, fg_color="transparent")
    head.grid(row=0, column=0, sticky="ew", padx=24, pady=(20, 8))
    ctk.CTkLabel(head, text="PDF → EPUB", font=F(26, "bold"), anchor="w").pack(fill="x")
    ctk.CTkLabel(head, text="Converta seus PDFs em EPUB para ler no Kindle.",
                 font=F(13), text_color=muted, anchor="w").pack(fill="x")

    # ---- Lista de arquivos ---------------------------------------------- #
    list_frame = ctk.CTkScrollableFrame(app, corner_radius=10)
    list_frame.grid(row=1, column=0, sticky="nsew", padx=24, pady=8)
    list_frame.grid_columnconfigure(0, weight=1)

    # ---- Opções ---------------------------------------------------------- #
    opt = ctk.CTkFrame(app, corner_radius=10)
    opt.grid(row=2, column=0, sticky="ew", padx=24, pady=8)
    opt.grid_columnconfigure(1, weight=1)
    opt.grid_columnconfigure(3, weight=1)
    pad = {"padx": 12, "pady": 6}

    ctk.CTkLabel(opt, text="Título", font=F(13), anchor="w").grid(row=0, column=0, sticky="w", **pad)
    e_title = ctk.CTkEntry(opt, font=F(13), placeholder_text="automático")
    e_title.grid(row=0, column=1, sticky="ew", **pad)
    ctk.CTkLabel(opt, text="Autor", font=F(13), anchor="w").grid(row=0, column=2, sticky="w", **pad)
    e_author = ctk.CTkEntry(opt, font=F(13), placeholder_text="automático")
    e_author.grid(row=0, column=3, sticky="ew", **pad)

    ctk.CTkLabel(opt, text="Idioma", font=F(13), anchor="w").grid(row=1, column=0, sticky="w", **pad)
    lang_menu = ctk.CTkOptionMenu(opt, values=["pt", "en", "es", "fr", "de", "it"],
                                  font=F(13), dropdown_font=F(13), width=90)
    lang_menu.set("pt")
    lang_menu.grid(row=1, column=1, sticky="w", **pad)

    cover_var = ctk.BooleanVar(value=True)
    img_var = ctk.BooleanVar(value=True)
    checks = ctk.CTkFrame(opt, fg_color="transparent")
    checks.grid(row=1, column=2, columnspan=2, sticky="w", **pad)
    ctk.CTkCheckBox(checks, text="Usar 1ª página como capa", variable=cover_var,
                    font=F(13)).pack(side="left", padx=(0, 16))
    ctk.CTkCheckBox(checks, text="Incluir imagens", variable=img_var,
                    font=F(13)).pack(side="left")

    ctk.CTkLabel(opt, text="Salvar em", font=F(13), anchor="w").grid(row=2, column=0, sticky="w", **pad)
    e_out = ctk.CTkEntry(opt, font=F(13), state="normal")
    e_out.insert(0, "Mesma pasta de cada PDF")
    e_out.configure(state="disabled")
    e_out.grid(row=2, column=1, columnspan=2, sticky="ew", **pad)

    def choose_out():
        d = filedialog.askdirectory(title="Pasta de saída")
        if d:
            state["out_dir"] = Path(d)
            e_out.configure(state="normal")
            e_out.delete(0, "end")
            e_out.insert(0, d)
            e_out.configure(state="disabled")

    ctk.CTkButton(opt, text="Escolher…", font=F(13), width=110,
                  command=choose_out).grid(row=2, column=3, sticky="e", **pad)

    # ---- Rodapé: progresso e botões ------------------------------------- #
    foot = ctk.CTkFrame(app, fg_color="transparent")
    foot.grid(row=3, column=0, sticky="ew", padx=24, pady=(8, 20))
    foot.grid_columnconfigure(0, weight=1)

    bar = ctk.CTkProgressBar(foot)
    bar.set(0)
    bar.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 6))
    status = ctk.CTkLabel(foot, text="Adicione um ou mais PDFs.", font=F(12),
                          text_color=muted, anchor="w")
    status.grid(row=1, column=0, sticky="w")

    btn_add = ctk.CTkButton(foot, text="Adicionar PDFs…", font=F(13), width=140)
    btn_clear = ctk.CTkButton(foot, text="Limpar", font=F(13), width=80,
                              fg_color="transparent", border_width=1,
                              text_color=("gray10", "gray90"))
    btn_open = ctk.CTkButton(foot, text="Abrir pasta", font=F(13), width=100,
                             fg_color="transparent", border_width=1,
                             text_color=("gray10", "gray90"), state="disabled")
    btn_go = ctk.CTkButton(foot, text="Converter", font=F(14, "bold"), width=130, height=36)
    btn_add.grid(row=1, column=1, padx=(8, 0))
    btn_clear.grid(row=1, column=2, padx=(8, 0))
    btn_open.grid(row=1, column=3, padx=(8, 0))
    btn_go.grid(row=2, column=0, columnspan=4, sticky="e", pady=(12, 0))

    # ---- Lógica ---------------------------------------------------------- #
    def short(name: str, n: int = 70) -> str:
        return name if len(name) <= n else name[: n - 1] + "…"

    def refresh():
        for w in list_frame.winfo_children():
            w.destroy()
        if not files:
            ctk.CTkLabel(list_frame, text="Nenhum PDF adicionado.\nClique em “Adicionar PDFs…”.",
                         font=F(13), text_color=muted, justify="center").grid(row=0, column=0, pady=50)
        for i, f in enumerate(files):
            row = ctk.CTkFrame(list_frame, fg_color="transparent")
            row.grid(row=i, column=0, sticky="ew", pady=1)
            row.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(row, text=short(f.name), font=F(13), anchor="w").grid(
                row=0, column=0, sticky="ew", padx=(8, 4))
            ctk.CTkButton(row, text="✕", width=28, height=28, font=F(13),
                          fg_color="transparent", hover_color=("gray80", "gray30"),
                          text_color=("gray20", "gray80"),
                          command=lambda i=i: remove(i)).grid(row=0, column=1)
        single = len(files) == 1
        for e in (e_title, e_author):
            e.configure(state="normal" if single else "disabled")
        if not single:
            e_title.delete(0, "end")
            e_author.delete(0, "end")

    def add():
        for f in filedialog.askopenfilenames(title="Escolha os PDFs",
                                             filetypes=[("PDF", "*.pdf")]):
            p = Path(f)
            if p not in files:
                files.append(p)
        refresh()
        status.configure(text=f"{len(files)} arquivo(s) na lista.")

    def remove(i: int):
        if not state["busy"]:
            files.pop(i)
            refresh()

    def clear():
        if not state["busy"]:
            files.clear()
            refresh()
            bar.set(0)
            status.configure(text="Adicione um ou mais PDFs.")

    def open_dir():
        d = state["last_dir"]
        if not d:
            return
        if sys.platform.startswith("win"):
            import os
            os.startfile(str(d))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(d)])
        else:
            subprocess.Popen(["xdg-open", str(d)])

    def set_progress(v: float):
        bar.set(min(max(v, 0), 1))

    def finish(ok: int, total: int, errors: list[str]):
        state["busy"] = False
        for b in (btn_go, btn_add, btn_clear):
            b.configure(state="normal")
        btn_open.configure(state="normal" if state["last_dir"] else "disabled")
        status.configure(text=f"Concluído: {ok} de {total} convertido(s).")
        if errors:
            messagebox.showerror("Alguns arquivos falharam", "\n\n".join(errors))

    def work(snapshot: list[Path], base: Options, single: bool):
        total, ok, errors = len(snapshot), 0, []
        for n, f in enumerate(snapshot, 1):
            app.after(0, lambda f=f, n=n: status.configure(
                text=f"Convertendo {short(f.name, 50)} ({n}/{total})…"))
            dest = (state["out_dir"] or f.parent) / f"{f.stem}.epub"
            o = Options(base.title if single else None, base.author if single else None,
                        base.lang, base.cover, base.images)
            try:
                convert(f, dest, o,
                        progress=lambda v, n=n: app.after(0, set_progress, (n - 1 + v) / total))
                state["last_dir"] = dest.parent
                ok += 1
            except Exception as e:  # noqa: BLE001
                errors.append(f"{f.name}: {e}")
        app.after(0, finish, ok, total, errors)

    def go():
        if state["busy"]:
            return
        if not files:
            return messagebox.showinfo("Aviso", "Adicione ao menos um PDF.")
        state["busy"] = True
        for b in (btn_go, btn_add, btn_clear, btn_open):
            b.configure(state="disabled")
        bar.set(0)
        base = Options(e_title.get().strip() or None, e_author.get().strip() or None,
                       lang_menu.get(), cover_var.get(), img_var.get())
        threading.Thread(target=work, args=(list(files), base, len(files) == 1),
                         daemon=True).start()

    btn_add.configure(command=add)
    btn_clear.configure(command=clear)
    btn_open.configure(command=open_dir)
    btn_go.configure(command=go)
    refresh()
    app.mainloop()


def main() -> int:
    ap = argparse.ArgumentParser(description="Converte PDF em EPUB para Kindle.")
    ap.add_argument("inputs", nargs="*", help="arquivos PDF ou pastas")
    ap.add_argument("-o", "--output", help="arquivo de saída (só com 1 PDF)")
    ap.add_argument("--outdir", help="pasta de saída")
    ap.add_argument("--title")
    ap.add_argument("--author")
    ap.add_argument("--lang", default="pt", help="idioma (padrão: pt)")
    ap.add_argument("--no-cover", action="store_true", help="não usar a 1ª página como capa")
    ap.add_argument("--no-images", action="store_true", help="não incluir imagens")
    ap.add_argument("--gui", action="store_true", help="abre a interface gráfica")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s: %(message)s")

    if args.gui or not args.inputs:
        run_gui()
        return 0

    pdfs = collect_pdfs(args.inputs)
    if not pdfs:
        log.error("Nenhum PDF encontrado.")
        return 1
    if args.output and len(pdfs) > 1:
        log.error("-o só pode ser usado com um único PDF; use --outdir.")
        return 1

    opts = Options(args.title, args.author, args.lang, not args.no_cover, not args.no_images)
    failed = 0
    for pdf in pdfs:
        if args.output:
            out = Path(args.output)
        else:
            out = (Path(args.outdir) if args.outdir else pdf.parent) / f"{pdf.stem}.epub"
        try:
            convert(pdf, out, opts)
        except Exception as e:  # noqa: BLE001
            log.error("%s: %s", pdf.name, e)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
