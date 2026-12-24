import os

from comfy_api.latest import io

from ..helpers.helper_functions import from_bold_fraktur_style, join_words_in_text, remove_joiners, repair_and_minify_json, to_bold_fraktur_style, unescape_string
from ..helpers.text_helpers import TEXT_FILE_DELIMITER_OPTIONS, concatenate_aligned_text_inputs, fingerprint_text_directory, load_text_file_as_list, load_text_files_from_directory, normalize_text_file_path, split_text_content, validate_text_directory


class UC_BoldFrakturTextStyle(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="UC_BoldFrakturTextStyle", display_name="Bold Fraktur Text style", category="advanced/text", inputs=[io.String.Input("text", multiline=True, default="", placeholder="Enter text to style...", tooltip="Plain text to turn into bold Gothic-style letters.")], outputs=[io.String.Output(display_name="fraktur_text", tooltip="Text converted into bold Gothic-style letters.")])

    @classmethod
    def execute(cls, text: str) -> io.NodeOutput:
        result = to_bold_fraktur_style(text)
        return io.NodeOutput(result)


class UC_UnBoldFrakturTextStyle(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="UC_UnBoldFrakturTextStyle", display_name="UnBoldFrakturTextStyle", category="advanced/text", inputs=[io.String.Input("text", multiline=True, default="", placeholder="Enter styled text to convert back...", tooltip="Bold Gothic-style text to turn back into normal letters.")], outputs=[io.String.Output(display_name="plain_text", tooltip="Text converted back to normal plain letters.")])

    @classmethod
    def execute(cls, text: str) -> io.NodeOutput:
        result = from_bold_fraktur_style(text)
        return io.NodeOutput(result)


class UC_WordJoiner(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="UC_WordJoiner", display_name="Word Joiner", category="advanced/text", inputs=[io.String.Input("text", multiline=True, default="", placeholder="Enter text to join...", tooltip="Text to add invisible spacers between characters so words stay glued together.")], outputs=[io.String.Output(display_name="joined_text", tooltip="Text with invisible word-joining characters added.")])

    @classmethod
    def execute(cls, text: str) -> io.NodeOutput:
        result = join_words_in_text(text)
        return io.NodeOutput(result)


class UC_UnWordJoiner(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="UC_UnWordJoiner", display_name="Remove Word Joiners", category="advanced/text", inputs=[io.String.Input("text", multiline=True, default="", placeholder="Enter text with joiners...", tooltip="Text that has invisible word-joining characters you want to remove.")], outputs=[io.String.Output(display_name="unjoined_text", tooltip="Text with invisible word-joining characters removed.")])

    @classmethod
    def execute(cls, text: str) -> io.NodeOutput:
        result = remove_joiners(text)
        return io.NodeOutput(result)


class UC_JSONMinifyRepair(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="UC_JSONMinifyRepair", display_name="JSON Minify and Repair", category="advanced/text", inputs=[io.String.Input("text", multiline=True, default="", placeholder="Enter prettified or malformed JSON here...", tooltip="Structured JSON text to clean up, fix small mistakes in, and shrink onto one line.")], outputs=[io.String.Output(display_name="json_text", tooltip="Cleaned and shortened JSON text on a single line.")])

    @classmethod
    def execute(cls, text: str) -> io.NodeOutput:
        result = repair_and_minify_json(text)
        return io.NodeOutput(result)


class UC_StringUnescape(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="UC_StringUnescape", display_name="String Unescape", category="advanced/text", inputs=[io.String.Input("text", multiline=True, default="", placeholder="Enter string with escaped characters...", tooltip="Text containing typed escape codes like \\n or \\t to turn into real line breaks and tabs.")], outputs=[io.String.Output(display_name="unescaped_text", tooltip="Text with escape codes replaced by real characters like line breaks and quotes.")])

    @classmethod
    def execute(cls, text: str) -> io.NodeOutput:
        result = unescape_string(text)
        return io.NodeOutput(result)


class UC_TextConcatenateAutogrow(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        text_template = io.Autogrow.TemplateNames(io.AnyType.Input("text", optional=True, tooltip="Piece of text to join with the other connected pieces."), names=[f"text_{index}" for index in range(1, 101)], min=0)
        return io.Schema(
            node_id="UC_TextConcatenateAutogrow",
            display_name="Concatenate Text (Autogrow)",
            category="advanced/text",
            inputs=[io.AnyType.Input("delimiter", optional=True, tooltip="Text placed between each connected input."), io.Autogrow.Input("text_inputs", template=text_template, optional=True, tooltip="Values joined in their input order.")],
            outputs=[io.String.Output(display_name="concatenated_text", tooltip="All connected text pieces joined into one string.")],
        )

    @classmethod
    def execute(cls, text_inputs: io.Autogrow.Type | None = None, delimiter="") -> io.NodeOutput:
        text_inputs = text_inputs or {}
        ordered_values = [value for _, value in sorted(text_inputs.items(), key=lambda item: int(item[0].removeprefix("text_")))]
        return io.NodeOutput(str(delimiter).join(str(value) for value in ordered_values))


class UC_TextConcatenateListsAutogrow(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        text_template = io.Autogrow.TemplateNames(io.AnyType.Input("text", optional=True, tooltip="Text value or list of text values to join in order."), names=[f"text_{index}" for index in range(1, 101)], min=0)
        return io.Schema(
            node_id="UC_TextConcatenateListsAutogrow",
            display_name="Concatenate Text Lists (Autogrow)",
            category="advanced/text",
            is_input_list=True,
            inputs=[io.AnyType.Input("delimiter", optional=True, tooltip="Use one delimiter for every output, or one delimiter per output."), io.Autogrow.Input("text_inputs", template=text_template, optional=True, tooltip="Use one value for every output, or one value per output.")],
            outputs=[io.String.Output("concatenated_text", display_name="concatenated_text", is_output_list=True, tooltip="List of joined text strings created from the connected values.")],
        )

    @classmethod
    def execute(cls, text_inputs: io.Autogrow.Type | None = None, delimiter: list | None = None) -> io.NodeOutput:
        return io.NodeOutput(concatenate_aligned_text_inputs(text_inputs, delimiter))


class UC_Newline(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="UC_Newline", display_name=r"\n", category="advanced/text", inputs=[], outputs=[io.String.Output(display_name=r"\n", tooltip="Outputs a single blank line break character to use as a separator.")])

    @classmethod
    def execute(cls) -> io.NodeOutput:
        return io.NodeOutput("\n")


class UC_LoadTextFilePath(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_LoadTextFilePath",
            display_name="Load Text (Path)",
            category="advanced/text",
            description="Loads any file as text from a path and outputs entries split by the chosen delimiter as a list.",
            inputs=[
                io.String.Input("file_path", multiline=False, placeholder="path/to/file.txt or X:/path/to/file.txt", tooltip="Path to the text file inside ComfyUI's input, output, or temp folder. Works with full or relative paths and either / or \\ slashes."),
                io.Combo.Input("delimiter", options=TEXT_FILE_DELIMITER_OPTIONS, default="Newline [\n] or [\r\n]", tooltip="Character or text that breaks the file into separate items in the output list."),
                io.String.Input("custom_delimiter", multiline=False, default="", optional=True, tooltip="Custom delimiter string used when 'Custom' is selected."),
                io.Boolean.Input("trim_entries", default=True, tooltip="When on, removes extra spaces and blank lines from the start and end of each item."),
                io.Boolean.Input("skip_empty", default=True, tooltip="When on, leaves out blank items created when splitting the file."),
            ],
            outputs=[io.String.Output("text_list", display_name="text_list", is_output_list=True, tooltip="List of text entries separated by the selected delimiter.")],
        )

    @classmethod
    def execute(cls, file_path: str, delimiter: str = "Newline [\n] or [\r\n]", custom_delimiter: str = "", trim_entries: bool = True, skip_empty: bool = True) -> io.NodeOutput:
        entries = load_text_file_as_list(file_path=file_path, delimiter=delimiter, custom_delimiter=custom_delimiter, trim_entries=trim_entries, skip_empty=skip_empty)
        return io.NodeOutput(entries)

    @classmethod
    def fingerprint_inputs(cls, file_path: str, **kwargs):
        normalized = normalize_text_file_path(file_path)
        if not normalized or not os.path.isfile(normalized):
            return ""
        stat = os.stat(normalized)
        return f"{normalized}:{stat.st_mtime_ns}:{stat.st_size}"

    @classmethod
    def validate_inputs(cls, file_path: str, **kwargs):
        try:
            normalized = normalize_text_file_path(file_path)
        except ValueError as exc:
            return str(exc)
        if not normalized:
            return "File path cannot be empty"
        if not os.path.isfile(normalized):
            return f"Invalid file path: {file_path} (resolved to: {normalized})"
        return True


class UC_LoadTextDirectory(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_LoadTextDirectory",
            display_name="Load Texts (Directory)",
            category="advanced/text",
            description="Reads .txt files from a folder in A-to-Z order and outputs each file as a full text item.",
            search_aliases=["load texts directory", "text folder", "import text directory", "batch text loader"],
            inputs=[
                io.String.Input("directory_path", multiline=False, placeholder="path/to/text-directory", tooltip="Folder containing your .txt files inside ComfyUI's input, output, or temp folder. Files are read in A-to-Z order."),
                io.Int.Input("start_index", default=0, min=0, step=1, tooltip="Which file to start from in A-to-Z order. 0 starts at the first file, 1 starts at the second file."),
                io.Int.Input("load_count", default=1, min=1, max=1024, step=1, tooltip="How many .txt files to load starting from start_index."),
            ],
            outputs=[io.String.Output("text_list", display_name="text_list", is_output_list=True, tooltip="List of file contents with one full text entry per loaded .txt file.")],
        )

    @classmethod
    def execute(cls, directory_path: str, start_index: int = 0, load_count: int = 1) -> io.NodeOutput:
        return io.NodeOutput(load_text_files_from_directory(directory_path, start_index=start_index, load_count=load_count))

    @classmethod
    def fingerprint_inputs(cls, directory_path: str, start_index: int = 0, load_count: int = 1):
        return fingerprint_text_directory(directory_path, start_index=start_index, load_count=load_count)

    @classmethod
    def validate_inputs(cls, directory_path: str, start_index: int = 0, load_count: int = 1):
        return validate_text_directory(directory_path, start_index=start_index, load_count=load_count)


class UC_MultilineTextToList(io.ComfyNode):

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="UC_MultilineTextToList",
            display_name="Multiline Text to List",
            category="advanced/text",
            description="Splits multiline text into separate list entries at each line break so downstream nodes run once per line.",
            inputs=[
                io.String.Input("text", multiline=True, default="", tooltip="Multiline text to split on line breaks. Connect a Text (Multiline) node or type entries directly, one per line."),
                io.Boolean.Input("trim_entries", default=True, tooltip="When on, removes extra spaces and tabs from the start and end of each line."),
                io.Boolean.Input("skip_empty", default=True, tooltip="When on, leaves out blank lines so empty entries are not sent downstream."),
            ],
            outputs=[io.AnyType.Output(id="list", display_name="list", is_output_list=True, tooltip="List of text entries, one per line. Uses Any output so it can connect to text nodes or converter nodes.")],
        )

    @classmethod
    def execute(cls, text: str, trim_entries: bool = True, skip_empty: bool = True) -> io.NodeOutput:
        entries = split_text_content(content=text, delimiter="Newline [\n] or [\r\n]", trim_entries=trim_entries, skip_empty=skip_empty)
        return io.NodeOutput(entries)
