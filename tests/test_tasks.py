import pytest
from PIL import Image

from gameqc.chat import image_part
from gameqc.tasks import INDEX, NAME, TaskChat, TaskPending


def text_messages(line="[1] (00:01) Give all allies the bonus now"):
    return [{"role": "system", "content": "只报告有把握的问题"}, {"role": "user", "content": line}]


def image_messages(tmp_path):
    path = tmp_path / "f.png"
    Image.new("RGB", (40, 20), "white").save(path)
    image, _ = image_part(path)
    parts = [{"type": "text", "text": "[图 1] 时间 00:01"}, image, {"type": "text", "text": "[图 2]"}, image]
    return [{"role": "system", "content": "只检查画面显示问题"}, {"role": "user", "content": parts}]


def test_text_task_written_then_answer_read(tmp_path):
    chat = TaskChat(tmp_path / "tasks", tmp_path / "answers")
    assert chat.name == NAME
    with pytest.raises(TaskPending):
        chat.complete(text_messages())
    [task] = chat.pending
    body = task.path.read_text(encoding="utf-8")
    assert task.kind == "文字审校" and task.id.startswith("文字_")
    assert (
        "只报告有把握的问题" in body and "Give all allies the bonus now" in body and str(task.answer) in body
    )
    task.answer.write_text('[{"id": 1, "type": "语法"}]', encoding="utf-8")
    # 换一个实例（下一次运行）：同样的请求编号不变，读到答案
    again = TaskChat(tmp_path / "tasks", tmp_path / "answers")
    assert '"语法"' in again.complete(text_messages()) and not again.pending


def test_image_task_saves_pictures_in_order(tmp_path):
    chat = TaskChat(tmp_path / "tasks", tmp_path / "answers")
    with pytest.raises(TaskPending):
        chat.complete(image_messages(tmp_path))
    [task] = chat.pending
    body = task.path.read_text(encoding="utf-8")
    pics = sorted((tmp_path / "tasks").glob(f"{task.id}_图*.png"))
    assert task.kind == "看图审校" and len(pics) == 2
    assert body.index("[图 1]") < body.index(str(pics[0])) < body.index("[图 2]") < body.index(str(pics[1]))
    assert "真的打开看" in body


def test_bad_answer_is_asked_again(tmp_path):
    chat = TaskChat(tmp_path / "tasks", tmp_path / "answers")
    with pytest.raises(TaskPending):
        chat.complete(text_messages())
    chat.pending[0].answer.write_text("没有发现问题。", encoding="utf-8")
    chat = TaskChat(tmp_path / "tasks", tmp_path / "answers")
    with pytest.raises(TaskPending):
        chat.complete(text_messages())
    [task] = chat.pending
    assert "不是一个 JSON 数组" in task.problem and task.problem in task.path.read_text(encoding="utf-8")
    index = chat.write_index()
    assert index.name == INDEX and "1 个" in index.read_text(encoding="utf-8")


def test_model_name_changes_task_ids(tmp_path):
    a, b = TaskChat(tmp_path / "t", tmp_path / "a"), TaskChat(tmp_path / "t", tmp_path / "a", model="gpt-x")
    for chat in (a, b):
        with pytest.raises(TaskPending):
            chat.complete(text_messages())
    assert b.name == "gpt-x（当前对话）" and a.pending[0].id != b.pending[0].id


def test_rejects_remote_images(tmp_path):
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}]}]
    with pytest.raises(ValueError):
        TaskChat(tmp_path / "t", tmp_path / "a").complete(msgs)
