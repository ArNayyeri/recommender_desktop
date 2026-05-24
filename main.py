import os
import sys
import json
import threading
import time
from datetime import datetime
from typing import List, Optional, Dict

# GUI (PyQt6)
from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
	QApplication,
	QMainWindow,
	QWidget,
	QVBoxLayout,
	QHBoxLayout,
	QLabel,
	QLineEdit,
	QPushButton,
	QTextEdit,
	QComboBox,
	QTabWidget,
	QListWidget,
	QListWidgetItem,
	QGroupBox,
	QFileDialog,
	QMessageBox,
	QScrollArea,
	QCheckBox,
	QFrame,
)

# API (Flask)
from flask import Flask, request
from flask_cors import CORS

# LLM
try:
	from openai import OpenAI
except Exception:
	OpenAI = None  # Allow running GUI without openai dependency for now


############################################################
# Simple data model for examples
############################################################
class ExamplesBundle:
	def __init__(self, field_name: str, field_type: str, examples: List[str], bad_examples: List[str],
				 field_description: str = "", global_description: str = ""):
		self.field_name = field_name
		self.field_type = field_type
		self.examples = examples or []
		self.bad_examples = bad_examples or []
		self.field_description = field_description or ""
		self.global_description = global_description or ""

	def to_dict(self) -> Dict:
		return {
			"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
			"field_name": self.field_name,
			"field_type": self.field_type,
			"field_description": self.field_description,
			"global_description": self.global_description,
			"examples": self.examples,
			"bad_examples": self.bad_examples,
		}


############################################################
# LLM client wrapper
############################################################
class LLMClient:
	def __init__(self):
		self.client = None
		self.base_url = None
		self.model_name = None
		self.api_key = None
		self.service = "local"  # local | openrouter | cerebras
		self.is_configured = False
		self.chat_history: List[Dict[str, str]] = []

	def configure(self, service: str, token: str, ollama_url: str = None):
		self.service = service
		self.api_key = token.strip() if token else None

		# Base URLs similar to recorder_server
		default_ollama_url = "http://localhost:11434/v1"
		openrouter_url = "https://openrouter.ai/api/v1"
		cerebras_url = "https://api.cerebras.ai/v1"

		if service == "local":
			self.base_url = ollama_url or default_ollama_url  # Use custom or default
			self.model_name = "gemma4:e4b"
			self.api_key = self.api_key or "ollama"  # dummy
		elif service == "openrouter":
			self.base_url = openrouter_url
			# You can change to preferred OpenRouter model
			self.model_name = "meta-llama/llama-3.1-8b-instruct"
		else:  # cerebras
			self.base_url = cerebras_url
			self.model_name = "llama3.1"

		if OpenAI is None:
			self.client = None
			self.is_configured = False
			return False

		try:
			self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)
			self.is_configured = True
			return True
		except Exception:
			self.client = None
			self.is_configured = False
			return False

	def _chat_completion(self, messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 1500) -> str:
		if not self.client or not self.is_configured:
			raise RuntimeError("LLM is not configured")
		resp = self.client.chat.completions.create(
			model=self.model_name,
			messages=messages,
			temperature=temperature,
			max_tokens=max_tokens,
		)
		return resp.choices[0].message.content

	def chat(self, user_text: str) -> str:
		self.chat_history.append({"role": "user", "content": user_text})
		try:
			answer = self._chat_completion(self.chat_history)
		except Exception as e:
			answer = f"خطا در مکالمه با مدل: {e}"
		self.chat_history.append({"role": "assistant", "content": answer})
		return answer

	def build_examples_prompt(self, field_name: str, field_type: str, field_desc: str, global_desc: str) -> str:
		return f"""
عنوان: تولید مثال‌های ورودی فرم

مشخصات فیلد:
- نام فیلد: {field_name}
- نوع فیلد: {field_type}
- توضیحات فیلد: {field_desc}
- توضیح کلی فرم/ورودی‌ها: {global_desc}

وظیفه:
- 5 مثال معتبر (examples)
- 5 مثال نامعتبر (bad_examples)

قوانین:
- مثال‌های معتبر باید با توضیحات و محدودیت‌ها سازگار باشند
- مثال‌های نامعتبر باید آگاهانه قوانین را نقض کنند

خروجی فقط JSON با ساختار زیر باشد و هیچ متن اضافی نیاور:
{{
  "examples": ["...", "...", "...", "...", "..."],
  "bad_examples": ["...", "...", "...", "...", "..."]
}}
"""

	def generate_examples(self, field_name: str, field_type: str, field_desc: str, global_desc: str) -> ExamplesBundle:
		if not self.is_configured:
			raise RuntimeError("LLM is not configured")
		prompt = self.build_examples_prompt(field_name, field_type, field_desc, global_desc)
		messages = [{"role": "user", "content": prompt}]
		raw = self._chat_completion(messages, temperature=0.0, max_tokens=800)
		examples, bad = [], []
		try:
			# Attempt to extract JSON object
			start = raw.find("{")
			end = raw.rfind("}")
			obj = json.loads(raw[start:end+1])
			examples = obj.get("examples") or []
			bad = obj.get("bad_examples") or []
		except Exception:
			# Fallback: simple variations
			examples = [f"{field_name}_مثال_{i+1}" for i in range(5)]
			bad = [f"{field_name}_نامعتبر_{i+1}" for i in range(5)]
		return ExamplesBundle(field_name, field_type, examples, bad, field_desc, global_desc)


############################################################
# Flask API server that leverages saved outputs
############################################################
class ApiServer:
	def __init__(self, save_dir: str, llm: LLMClient):
		self.save_dir = save_dir
		self.llm = llm
		self.app = Flask(__name__)
		CORS(self.app)
		self._register_routes()
		
	def _expand_examples_with_llm(self, bundles: List[ExamplesBundle], needed: int, target: int) -> List[List[str]]:
		"""Generate additional examples using LLM to reach target combinations"""
		import math
		
		# Calculate how many examples each field needs
		num_fields = len(bundles)
		if num_fields == 0:
			return []
		
		# Target examples per field to get close to target combinations
		# target ≈ examples_per_field ^ num_fields
		target_per_field = max(5, int(math.ceil(target ** (1 / num_fields))))
		
		expanded = []
		for bundle in bundles:
			current_examples = bundle.examples[:]
			extras_needed = target_per_field - len(current_examples)
			
			if extras_needed > 0 and self.llm.is_configured:
				# Generate more examples with LLM
				prompt = f"""
فیلد: {bundle.field_name}
توضیحات: {bundle.field_description}
توضیح کلی: {bundle.global_description}

مثال‌های موجود: {current_examples}

لطفاً {extras_needed} مثال معتبر جدید و متفاوت برای این فیلد تولید کن.
فقط یک آرایه JSON برگردان:
["مثال1", "مثال2", ...]
"""
				try:
					raw = self.llm._chat_completion(
						[{"role": "user", "content": prompt}],
						temperature=0.5,
						max_tokens=500
					)
					# Parse JSON array
					start = raw.find("[")
					end = raw.rfind("]")
					if start != -1 and end != -1:
						new_examples = json.loads(raw[start:end+1])
						# Add unique examples only
						for ex in new_examples:
							if ex not in current_examples:
								current_examples.append(ex)
				except Exception:
					pass  # Keep existing examples if LLM fails
			
			expanded.append(current_examples)
		
		return expanded

	def _register_routes(self):
		@self.app.route('/chat', methods=['POST'])
		def chat_endpoint():
			try:
				data = request.get_json(force=True)
				text = data.get('message', '')
				if not text:
					return {"error": "message is required"}, 400
				answer = self.llm.chat(text)
				return {"reply": answer}, 200
			except Exception as e:
				return {"error": str(e)}, 500

		@self.app.route('/generate_test_cases', methods=['POST'])
		def generate_test_cases_endpoint():
			"""
			Generate CSV of combinations from saved JSON files.
			If combinations are fewer than requested, uses LLM to generate more examples.

			Body JSON:
			{
			  "output_csv_path": "...",
			  "source_dir": "...",  # optional - path to folder with JSON files (default: current run folder)
			  "num_test_cases": 50,
			  "filter_fields": ["username", "email"]  # optional
			}
			"""
			try:
				data = request.get_json(force=True)
				output_csv_path = data.get('output_csv_path')
				source_dir = data.get('source_dir') or self.save_dir  # Use provided dir or default
				num_test_cases = int(data.get('num_test_cases', 50))
				filter_fields = data.get('filter_fields') or None
				if not output_csv_path:
					return {"error": "output_csv_path is required"}, 400

				bundles = self._load_all_bundles(filter_fields, source_dir)
				if not bundles:
					return {"error": f"No saved example bundles found in {source_dir}"}, 404

				# Build combinations from VALID examples only
				headers = [b.field_name for b in bundles]
				lists = [b.examples for b in bundles]

				from itertools import product
				combos = list(product(*lists))

				# If we need more combinations, generate additional examples with LLM
				if len(combos) < num_test_cases and self.llm.is_configured:
					needed = num_test_cases - len(combos)
					# Calculate how many more examples we need per field
					# We'll add examples to each field to increase the product
					expanded_lists = self._expand_examples_with_llm(bundles, needed, num_test_cases)
					combos = list(product(*expanded_lists))

				if len(combos) > num_test_cases:
					combos = combos[:num_test_cases]

				# Write CSV
				import csv
				os.makedirs(os.path.dirname(output_csv_path) or '.', exist_ok=True)
				with open(output_csv_path, 'w', newline='', encoding='utf-8') as f:
					w = csv.writer(f)
					w.writerow(headers)
					for row in combos:
						w.writerow(row)

				return {
					"status": "success",
					"headers": headers,
					"count": len(combos),
					"path": output_csv_path,
					"generated_extra": len(combos) > len(list(product(*lists)))
				}, 200
			except Exception as e:
				return {"error": f"Failed to generate: {e}"}, 500

		
	def _load_all_bundles(self, filter_fields: Optional[List[str]] = None, source_dir: Optional[str] = None) -> List[ExamplesBundle]:
		bundles: List[ExamplesBundle] = []
		target_dir = source_dir or self.save_dir
		if not os.path.isdir(target_dir):
			return bundles
		for name in os.listdir(target_dir):
			if not name.lower().endswith('.json'):
				continue
			p = os.path.join(target_dir, name)
			try:
				with open(p, 'r', encoding='utf-8') as f:
					obj = json.load(f)
				field_name = obj.get('field_name') or name
				if filter_fields and field_name not in filter_fields:
					continue
				bundles.append(
					ExamplesBundle(
						field_name=field_name,
						field_type=obj.get('field_type') or 'text',
						examples=obj.get('examples') or [],
						bad_examples=obj.get('bad_examples') or [],
						field_description=obj.get('field_description') or '',
						global_description=obj.get('global_description') or '',
					)
				)
			except Exception:
				continue
		# Keep stable order by timestamp or filename
		return sorted(bundles, key=lambda b: b.field_name.lower())

	def start_in_background(self, port: int = 5050):
		def runner():
			try:
				self.app.run(port=port, debug=False)
			except Exception as e:
				print(f"API server failed: {e}")
		t = threading.Thread(target=runner, daemon=True)
		t.start()


############################################################
# Main PyQt6 Window
############################################################
class MainWindow(QMainWindow):
	def __init__(self):
		super().__init__()
		self.setWindowTitle("تولیدکننده مثال‌های فیلد - PyQt6")
		self.resize(900, 650)

		QApplication.setLayoutDirection(Qt.LayoutDirection.RightToLeft)  # Persian-friendly
		self.font = QtGui.QFont("Tahoma", 10)
		self.setFont(self.font)

		# Storage - create unique folder for each run
		run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
		self.base_save_dir = os.path.join(os.getcwd(), "generated_examples")
		self.save_dir = os.path.join(self.base_save_dir, f"run_{run_id}")
		os.makedirs(self.save_dir, exist_ok=True)

		print(f"پوشه ذخیره این اجرا: {self.save_dir}")

		# LLM
		self.llm = LLMClient()

		# API server
		self.api = ApiServer(self.save_dir, self.llm)
		self.api.start_in_background(port=5050)

	    # UI
		self._init_ui()
		self._apply_dark_theme()  # Start with dark theme, or use _apply_light_theme() for lightZ
	

	# ------------------------- UI setup -------------------------
	def _init_ui(self):
		central = QWidget()
		root = QVBoxLayout()
		central.setLayout(root)
		self.setCentralWidget(central)

		# Config group
		cfg = QGroupBox("تنظیمات LLM")
		cfg_layout = QVBoxLayout()
		cfg.setLayout(cfg_layout)

		# Top row: service, token, configure button
		top_row = QHBoxLayout()
		self.service_combo = QComboBox()
		self.service_combo.addItems(["local", "openrouter", "cerebras"])
		self.service_combo.currentTextChanged.connect(self._on_service_changed)
		self.token_edit = QLineEdit()
		self.token_edit.setPlaceholderText("API Token")
		self.configure_btn = QPushButton("پیکربندی")
		self.configure_btn.clicked.connect(self.on_configure)
		self.status_lbl = QLabel("وضعیت: پیکربندی نشده")
		self.theme_btn = QPushButton("☀️ روشن")  # Light mode button
		self.theme_btn.clicked.connect(self._toggle_theme)

		top_row.addWidget(QLabel("سرویس:"))
		top_row.addWidget(self.service_combo)
		top_row.addWidget(QLabel("توکن:"))
		top_row.addWidget(self.token_edit)
		top_row.addWidget(self.configure_btn)
		top_row.addWidget(self.status_lbl)
		top_row.addWidget(self.theme_btn)

		# Bottom row: ollama address (hidden by default)
		bottom_row = QHBoxLayout()
		self.ollama_label = QLabel("آدرس Ollama (IP/hostname):")
		self.ollama_address_edit = QLineEdit()
		self.ollama_address_edit.setPlaceholderText("مثال: localhost یا 1.1.1.1")
		self.ollama_address_edit.setText("localhost")  # Just the hostname
		# Visible by default since "local" is the default service
		bottom_row.addWidget(self.ollama_label)
		bottom_row.addWidget(self.ollama_address_edit)
		bottom_row.addStretch()

		cfg_layout.addLayout(top_row)
		cfg_layout.addLayout(bottom_row)

		# Field group
		fld = QGroupBox("اطلاعات فیلد")
		fld_layout = QVBoxLayout()
		fld.setLayout(fld_layout)

		row1 = QHBoxLayout()
		self.field_name_edit = QLineEdit()
		self.field_name_edit.setPlaceholderText("نام فیلد")
		row1.addWidget(QLabel("نام فیلد:"))
		row1.addWidget(self.field_name_edit)

		row2 = QHBoxLayout()
		self.global_desc = QTextEdit()
		self.global_desc.setPlaceholderText("توضیح کلی فرم/ورودی‌ها...")
		self.field_desc = QTextEdit()
		self.field_desc.setPlaceholderText("توضیحات و محدودیت‌های همین فیلد...")
		row2.addWidget(QLabel("توضیح کلی:"))
		row2.addWidget(self.global_desc)
		row2.addWidget(QLabel("توضیحات فیلد:"))
		row2.addWidget(self.field_desc)

		self.generate_btn = QPushButton("تولید مثال‌ها (۵ معتبر + ۵ نامعتبر)")
		self.generate_btn.clicked.connect(self.on_generate_examples)
		self.generate_btn.setEnabled(False)

		fld_layout.addLayout(row1)
		fld_layout.addLayout(row2)
		fld_layout.addWidget(self.generate_btn)

		# Tabs: Examples & Chat
		tabs = QTabWidget()

		# Examples tab
		ex_tab = QWidget()
		ex_layout = QVBoxLayout()
		ex_tab.setLayout(ex_layout)

		# Scrollable area for examples with checkboxes
		self.examples_scroll = QScrollArea()
		self.examples_scroll.setWidgetResizable(True)
		self.examples_container = QWidget()
		self.examples_vbox = QVBoxLayout()
		self.examples_container.setLayout(self.examples_vbox)
		self.examples_scroll.setWidget(self.examples_container)

		# Store example rows: list of dicts {"kind": "valid"|"invalid", "value": str, "checkbox": QCheckBox}
		self.example_rows: List[Dict] = []

		ex_layout.addWidget(QLabel("مثال‌ها (تیک = تأیید، بدون تیک = رد)"))
		ex_layout.addWidget(self.examples_scroll)

		btn_row = QHBoxLayout()
		self.recheck_btn = QPushButton("بررسی مجدد موارد رد شده")
		self.recheck_btn.clicked.connect(self.on_recheck_rejected)
		self.recheck_btn.setEnabled(False)
		self.save_btn = QPushButton("ذخیره به فایل JSON")
		self.save_btn.clicked.connect(self.on_save_current)
		self.save_btn.setEnabled(False)
		self.clear_btn = QPushButton("پاک‌سازی لیست‌ها")
		self.clear_btn.clicked.connect(self.on_clear_lists)
		self.chat_examples_btn = QPushButton("چت درباره این مثال‌ها")
		self.chat_examples_btn.clicked.connect(self.on_chat_about_examples)
		self.chat_examples_btn.setEnabled(False)
		btn_row.addWidget(self.recheck_btn)
		btn_row.addWidget(self.chat_examples_btn)
		btn_row.addWidget(self.save_btn)
		btn_row.addWidget(self.clear_btn)
		ex_layout.addLayout(btn_row)

		# Chat tab
		chat_tab = QWidget()
		chat_layout = QVBoxLayout()
		chat_tab.setLayout(chat_layout)
		self.chat_view = QTextEdit()
		self.chat_view.setReadOnly(True)
		self.chat_input = QLineEdit()
		self.chat_input.setPlaceholderText("پیام خود را برای مدل بنویسید...")
		self.chat_send_btn = QPushButton("ارسال")
		self.chat_send_btn.clicked.connect(self.on_chat_send)
		chat_row = QHBoxLayout()
		chat_row.addWidget(self.chat_input)
		chat_row.addWidget(self.chat_send_btn)
		chat_layout.addWidget(self.chat_view)
		chat_layout.addLayout(chat_row)

		tabs.addTab(ex_tab, "مثال‌ها")
		tabs.addTab(chat_tab, "چت")

		root.addWidget(cfg)
		root.addWidget(fld)
		root.addWidget(tabs)

	# ------------------------- Actions -------------------------
	def on_configure(self):
		service = self.service_combo.currentText()
		token = self.token_edit.text().strip()
        
		# Construct full Ollama URL from hostname only
		ollama_url = None
		if service == "local":
			hostname = self.ollama_address_edit.text().strip() or "localhost"
			ollama_url = f"http://{hostname}:11434/v1"
        
		ok = self.llm.configure(service, token, ollama_url)
		if ok:
			self.status_lbl.setText("وضعیت: پیکربندی شد")
			self.generate_btn.setEnabled(True)
		else:
			self.status_lbl.setText("وضعیت: خطا در پیکربندی")
			self.generate_btn.setEnabled(False)

	def on_generate_examples(self):
		field_name = self.field_name_edit.text().strip()
		field_type = "text"  # fixed
		field_desc = self.field_desc.toPlainText().strip()
		global_desc = self.global_desc.toPlainText().strip()
		if not field_name:
			QMessageBox.warning(self, "هشدار", "نام فیلد را وارد کنید")
			return

		self.generate_btn.setEnabled(False)
		self._clear_example_rows()

		def worker():
			try:
				bundle = self.llm.generate_examples(field_name, field_type, field_desc, global_desc)
				QtCore.QMetaObject.invokeMethod(
					self, "_populate_examples", QtCore.Qt.ConnectionType.QueuedConnection,
					QtCore.Q_ARG(object, bundle)
				)
			except Exception as e:
				QtCore.QMetaObject.invokeMethod(
					self, "_show_error", QtCore.Qt.ConnectionType.QueuedConnection,
					QtCore.Q_ARG(object, f"خطا در تولید مثال‌ها: {e}")
				)
			finally:
				QtCore.QMetaObject.invokeMethod(
					self.generate_btn, "setEnabled", QtCore.Qt.ConnectionType.QueuedConnection,
					QtCore.Q_ARG(bool, True)
				)

		threading.Thread(target=worker, daemon=True).start()

	@QtCore.pyqtSlot(object)
	def _populate_examples(self, bundle: ExamplesBundle):
		self._clear_example_rows()
		# Valid examples
		for v in bundle.examples:
			self._add_example_row("valid", v, checked=True)
		# Invalid examples
		for v in bundle.bad_examples:
			self._add_example_row("invalid", v, checked=True)
		# Keep latest bundle for save
		self._last_bundle = bundle
		self.save_btn.setEnabled(True)
		self.recheck_btn.setEnabled(True)
		self.chat_examples_btn.setEnabled(True)

	def _add_example_row(self, kind: str, value: str, checked: bool = True):
		frame = QFrame()
		row_layout = QHBoxLayout()
		frame.setLayout(row_layout)
		label_kind = "معتبر" if kind == "valid" else "نامعتبر"
		cb = QCheckBox(f"[{label_kind}] {value}")
		cb.setChecked(checked)
		row_layout.addWidget(cb)
		self.examples_vbox.addWidget(frame)
		self.example_rows.append({"kind": kind, "value": value, "checkbox": cb, "frame": frame})

	def _clear_example_rows(self):
		for row in self.example_rows:
			row["frame"].deleteLater()
		self.example_rows.clear()

	@QtCore.pyqtSlot(object)
	def _show_error(self, msg: str):
		QMessageBox.critical(self, "خطا", msg)

	def on_save_current(self):
		if not self.example_rows:
			QMessageBox.information(self, "اطلاع", "ابتدا مثال‌ها را تولید کنید")
			return
		# Collect current (possibly updated) values from UI
		valid_examples = [r["value"] for r in self.example_rows if r["kind"] == "valid"]
		invalid_examples = [r["value"] for r in self.example_rows if r["kind"] == "invalid"]
		field_name = self.field_name_edit.text().strip() or "field"
		field_desc = self.field_desc.toPlainText().strip()
		global_desc = self.global_desc.toPlainText().strip()

		data = {
			"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
			"field_name": field_name,
			"field_type": "text",
			"field_description": field_desc,
			"global_description": global_desc,
			"examples": valid_examples,
			"bad_examples": invalid_examples,
		}
		ts = datetime.now().strftime("%Y%m%d_%H%M%S")
		fname = f"{field_name}_{ts}.json"
		path = os.path.join(self.save_dir, fname)
		try:
			with open(path, 'w', encoding='utf-8') as f:
				json.dump(data, f, ensure_ascii=False, indent=2)
			QMessageBox.information(self, "ذخیره شد", f"فایل ذخیره شد:\n{path}")
		except Exception as e:
			QMessageBox.critical(self, "خطا", f"ذخیره‌سازی ناموفق: {e}")

	def on_clear_lists(self):
		self._clear_example_rows()
		self.save_btn.setEnabled(False)
		self.recheck_btn.setEnabled(False)
		self.chat_examples_btn.setEnabled(False)
		if hasattr(self, "_last_bundle"):
			delattr(self, "_last_bundle")

	def on_recheck_rejected(self):
		"""Re-generate only rejected (unchecked) examples"""
		rejected = [r for r in self.example_rows if not r["checkbox"].isChecked()]
		if not rejected:
			QMessageBox.information(self, "اطلاع", "همه مثال‌ها تأیید شده‌اند")
			return
		field_name = self.field_name_edit.text().strip() or "field"
		field_desc = self.field_desc.toPlainText().strip()
		global_desc = self.global_desc.toPlainText().strip()

		self.recheck_btn.setEnabled(False)

		def worker():
			try:
				for row in rejected:
					kind = row["kind"]
					old_val = row["value"]
					new_val = self._regenerate_single(kind, old_val, field_name, field_desc, global_desc)
					QtCore.QMetaObject.invokeMethod(
						self, "_update_row_value", QtCore.Qt.ConnectionType.QueuedConnection,
						QtCore.Q_ARG(object, row), QtCore.Q_ARG(object, new_val)
					)
			except Exception as e:
				QtCore.QMetaObject.invokeMethod(
					self, "_show_error", QtCore.Qt.ConnectionType.QueuedConnection,
					QtCore.Q_ARG(object, f"خطا در بازتولید: {e}")
				)
			finally:
				QtCore.QMetaObject.invokeMethod(
					self.recheck_btn, "setEnabled", QtCore.Qt.ConnectionType.QueuedConnection,
					QtCore.Q_ARG(bool, True)
				)

		threading.Thread(target=worker, daemon=True).start()

	def _regenerate_single(self, kind: str, old_value: str, field_name: str, field_desc: str, global_desc: str) -> str:
		"""Ask LLM for a replacement example"""
		prompt = f"""
یک مثال جایگزین برای فیلد «{field_name}» تولید کن.
توضیحات فیلد: {field_desc}
توضیح کلی: {global_desc}

مثال قبلی که رد شد: {old_value}
نوع مثال: {'معتبر' if kind == 'valid' else 'نامعتبر'}

فقط یک مقدار جدید برگردان (بدون توضیح اضافی).
"""
		messages = [{"role": "user", "content": prompt}]
		raw = self.llm._chat_completion(messages, temperature=0.3, max_tokens=100)
		return raw.strip().strip('"').strip()

	@QtCore.pyqtSlot(object, object)
	def _update_row_value(self, row: Dict, new_val: str):
		row["value"] = new_val
		label_kind = "معتبر" if row["kind"] == "valid" else "نامعتبر"
		row["checkbox"].setText(f"[{label_kind}] {new_val}")
		row["checkbox"].setChecked(True)

	def on_chat_about_examples(self):
		"""Add current examples to chat history as context, then switch to chat tab"""
		if not self.example_rows:
			return
		valid_ex = [r["value"] for r in self.example_rows if r["kind"] == "valid"]
		invalid_ex = [r["value"] for r in self.example_rows if r["kind"] == "invalid"]
		context_msg = f"""مثال‌های فعلی برای فیلد «{self.field_name_edit.text()}»:
معتبر: {valid_ex}
نامعتبر: {invalid_ex}
"""
		self.llm.chat_history.append({"role": "user", "content": context_msg})
		self.llm.chat_history.append({"role": "assistant", "content": "مثال‌ها را دریافت کردم. سوالی دارید؟"})
		self.chat_view.append(f"کاربر: {context_msg}")
		self.chat_view.append("مدل: مثال‌ها را دریافت کردم. سوالی دارید؟")
		# Switch to chat tab (index 1)
		self.findChild(QTabWidget).setCurrentIndex(1)

	def on_chat_send(self):
		text = self.chat_input.text().strip()
		if not text:
			return
		self.chat_input.clear()
		self.chat_view.append(f"کاربر: {text}")

		def worker():
			try:
				reply = self.llm.chat(text)
			except Exception as e:
				reply = f"خطا در مکالمه: {e}"
			QtCore.QMetaObject.invokeMethod(
				self, "_append_chat_reply", Qt.ConnectionType.QueuedConnection,
				QtCore.Q_ARG(object, reply)
			)

		threading.Thread(target=worker, daemon=True).start()

	@QtCore.pyqtSlot(object)
	def _append_chat_reply(self, reply: str):
		self.chat_view.append(f"مدل: {reply}")

	def _on_service_changed(self, service: str):
		"""Show/hide ollama address field based on service selection"""
		is_local = service == "local"
		self.ollama_address_edit.setVisible(is_local)
		self.ollama_label.setVisible(is_local)

	def _apply_light_theme(self):
		"""Apply light theme"""
		style = """
			QMainWindow, QWidget, QGroupBox, QTabWidget { background-color: #ffffff; color: #000000; }
			QLineEdit, QTextEdit, QListWidget { background-color: #f5f5f5; color: #000000; border: 1px solid #cccccc; }
			QPushButton { background-color: #e0e0e0; color: #000000; border: 1px solid #999999; padding: 5px; }
			QPushButton:hover { background-color: #d0d0d0; }
			QLabel { color: #000000; }
			QComboBox { background-color: #f5f5f5; color: #000000; border: 1px solid #cccccc; }
			QCheckBox { color: #000000; }
		"""
		QApplication.instance().setStyle('Fusion')
		self.setStyleSheet(style)
		self.current_theme = "light"

	def _apply_dark_theme(self):
		"""Apply dark theme"""
		style = """
			QMainWindow, QWidget, QGroupBox, QTabWidget { background-color: #2b2b2b; color: #ffffff; }
			QLineEdit, QTextEdit, QListWidget { background-color: #1e1e1e; color: #ffffff; border: 1px solid #555555; }
			QPushButton { background-color: #404040; color: #ffffff; border: 1px solid #666666; padding: 5px; }
			QPushButton:hover { background-color: #505050; }
			QLabel { color: #ffffff; }
			QComboBox { background-color: #1e1e1e; color: #ffffff; border: 1px solid #555555; }
			QCheckBox { color: #ffffff; }
			QScrollArea { background-color: #2b2b2b; }
		"""
		QApplication.instance().setStyle('Fusion')
		self.setStyleSheet(style)
		self.current_theme = "dark"

	def _toggle_theme(self):
		"""Toggle between light and dark theme"""
		if hasattr(self, 'current_theme') and self.current_theme == "dark":
			self._apply_light_theme()
			self.theme_btn.setText("🌙 تاریک")
		else:
			self._apply_dark_theme()
			self.theme_btn.setText("☀️ روشن")

def main():
	app = QApplication(sys.argv)
	win = MainWindow()
	win.show()
	sys.exit(app.exec())


if __name__ == "__main__":
	main()

