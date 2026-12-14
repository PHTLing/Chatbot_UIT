import os
import subprocess

def convert_doc_to_docx(folder_path):
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".doc") and not filename.lower().endswith(".docx"):
            file_path = os.path.join(folder_path, filename)

            subprocess.run([
                "libreoffice",
                "--headless",
                "--convert-to", "docx",
                "--outdir", folder_path,
                file_path
            ], check=True)