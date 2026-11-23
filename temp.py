"""Объединение CSV: заголовок есть только в первом выбранном файле."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox


def merge_csv_files(file_paths):
    """Последующие файлы без заголовка дописываются целиком, по порядку."""
    paths = [Path(path) for path in file_paths]
    if not paths:
        raise ValueError("Не выбраны CSV-файлы.")

    first = paths[0]
    with first.open("rb") as source:
        header = source.readline()
    if not header:
        raise ValueError(f"Первый файл пуст: {first}")
    newline = b"\r\n" if header.endswith(b"\r\n") else b"\n"
    suffix = 1
    while True:
        ending = "_merged" if suffix == 1 else f"_merged_{suffix}"
        output_path = first.with_name(f"{first.stem}{ending}{first.suffix}")
        try:
            output = output_path.open("xb")
            break
        except FileExistsError:
            suffix += 1

    try:
        with output:
            last_byte = b"\n"
            for index, path in enumerate(paths):
                with path.open("rb") as source:
                    chunk = source.read(1024 * 1024)
                    if index > 0:
                        # BOM — признак кодировки файла, а не часть первой строки данных.
                        chunk = chunk.removeprefix(b"\xef\xbb\xbf")
                    if chunk and last_byte not in (b"\n", b"\r"):
                        output.write(newline)
                    while chunk:
                        output.write(chunk)
                        last_byte = chunk[-1:]
                        chunk = source.read(1024 * 1024)
    except BaseException:
        output_path.unlink(missing_ok=True)
        raise
    return output_path


def main():
    root = tk.Tk()
    root.withdraw()
    try:
        file_paths = filedialog.askopenfilenames(
            parent=root,
            title="Выберите CSV для объединения (первый файл задаёт имя и заголовок)",
            filetypes=[("CSV", "*.csv"), ("Все файлы", "*.*")],
        )
        if not file_paths:
            return
        try:
            output_path = merge_csv_files(file_paths)
        except (OSError, ValueError) as error:
            messagebox.showerror("Ошибка объединения CSV", str(error), parent=root)
            return
        messagebox.showinfo(
            "CSV объединены",
            f"Объединено файлов: {len(file_paths)}\n"
            f"Первый файл: {Path(file_paths[0]).name}\n"
            f"Результат: {output_path}",
            parent=root,
        )
        print(output_path)
    finally:
        root.destroy()


if __name__ == "__main__":
    main()
