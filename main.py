import sys
import json
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QHBoxLayout, QTextBrowser, QLineEdit, QPushButton
import chatglm_cpp
from llama_cpp import Llama

class Llama_Thread(QThread):
    finished = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.llm = Llama(
                model_path="qwen1_5-14b-chat-q4_0.gguf"
            )

    def run(self):
        response_data = self.llm.create_chat_completion(
        messages = [
            {"role": "user", "content": self.context}
        ])
        content = response_data['choices'][0]['message']['content']
        self.finished.emit(content)

class ChatGLM_Thread(QThread):
    finished = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.pipeline = chatglm_cpp.Pipeline("chatglm-ggml.bin")

    def run(self):
        result = self.pipeline.chat([chatglm_cpp.ChatMessage(role="user", content=self.context)])
        self.finished.emit(result.content)

class MyWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.last_sent_text = ""
        self.model_result = ""
        self.initUI()

    def initUI(self):
        # 创建布局
        main_layout = QVBoxLayout(self)
        bottom_layout = QHBoxLayout()

        # 创建控件
        self.text_browser = QTextBrowser()
        self.line_edit = QLineEdit()
        self.send_button = QPushButton('发送')
        self.regenerate_button = QPushButton('重新生成')
        self.satisfy_button = QPushButton('满意')
        self.satisfy_button.hide()  # 隐藏满意按钮

        # 设置控件占比
        self.text_browser.setFixedHeight(400)
        self.line_edit.setFixedHeight(40)
        self.send_button.setFixedWidth(100)
        self.regenerate_button.setFixedWidth(100)

        # 添加控件到布局
        main_layout.addWidget(self.text_browser, 8)
        main_layout.addWidget(self.line_edit, 1)
        main_layout.addLayout(bottom_layout)

        bottom_layout.addWidget(self.send_button)
        bottom_layout.addWidget(self.satisfy_button)
        bottom_layout.addWidget(self.regenerate_button)

        self.regenerate_button.setEnabled(False)

        # 信号连接
        self.send_button.clicked.connect(self.on_send_button_clicked)
        self.regenerate_button.clicked.connect(self.on_regenerate_button_clicked)
        self.satisfy_button.clicked.connect(self.on_satisfy_button_clicked)

        # 设置窗口属性
        self.setGeometry(100, 100, 600, 500)
        self.setWindowTitle('基于用户反馈的语料采集系统')
        self.show()

    def on_send_button_clicked(self):
        if self.line_edit.text():
            self.last_sent_text = self.line_edit.text()
            self.line_edit.clear()
            self.send_button.setEnabled(False)
            self.regenerate_button.setEnabled(False)

            self.chatglm_thread = ChatGLM_Thread()
            self.chatglm_thread.context = self.last_sent_text
            self.chatglm_thread.finished.connect(self.on_model_thread_finished)
            self.chatglm_thread.start()

    def on_model_thread_finished(self, result):
        self.model_result = result
        self.text_browser.setText(result)
        self.send_button.setEnabled(True)
        self.satisfy_button.setEnabled(True)
        self.regenerate_button.setEnabled(True)

    def on_regenerate_button_clicked(self):
        self.satisfy_button.show()  # 显示满意按钮
        self.send_button.hide()
        self.satisfy_button.setEnabled(False)
        self.send_button.setEnabled(False)
        self.regenerate_button.setEnabled(False)
        self.line_edit.setEnabled(False)

        self.llama_thread = Llama_Thread()
        self.llama_thread.context = self.last_sent_text
        self.llama_thread.finished.connect(self.on_model_thread_finished)
        self.llama_thread.start()

    def on_satisfy_button_clicked(self):
        conversation_data = {
            "conversations": [
                {"role": "user", "content": self.last_sent_text},
                {"role": "assistant", "content": self.model_result}
            ]
        }

        with open('conversation.json', 'a', encoding='utf-8') as file:
            json.dump(conversation_data, file, ensure_ascii=False)
            file.write('\n')

        self.last_sent_text = ""
        self.regenerate_button.setEnabled(False)
        self.satisfy_button.setEnabled(False)
        self.line_edit.setEnabled(True)
        self.satisfy_button.hide()
        self.send_button.show()
        self.send_button.setEnabled(True)
        self.text_browser.clear()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MyWindow()
    sys.exit(app.exec_())
