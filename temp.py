"""Объединение CSV с одной строкой заголовка без изменения формата данных."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox


def merge_csv_files(file_paths):
    """Дописывает строки файлов по порядку; заголовок сохраняется один раз."""
    paths = [Path(path) for path in file_paths]
    if not paths:
        raise ValueError("Не выбраны CSV-файлы.")

    headers = []
    for path in paths:
        with path.open("rb") as source:
            header = source.readline()
        if not header:
            raise ValueError(f"Пустой файл: {path}")
        headers.append(header)

    # UTF-8 BOM допускается в начале каждого входного файла.
    def normalized_header(header):
        return header.removeprefix(b"\xef\xbb\xbf").rstrip(b"\r\n")

    for path, header in zip(paths[1:], headers[1:]):
        if normalized_header(header) != normalized_header(headers[0]):
            raise ValueError(f"Столбцы или разделитель отличаются от первого файла: {path}")

    newline = b"\r\n" if headers[0].endswith(b"\r\n") else b"\n"
    first = paths[0]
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
            output.write(headers[0])
            last_byte = headers[0][-1:]
            for path in paths:
                with path.open("rb") as source:
                    source.readline()  # Заголовок уже взят из первого файла.
                    chunk = source.read(1024 * 1024)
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
