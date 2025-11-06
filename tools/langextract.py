from collections.abc import Generator
from typing import Any

from dify_plugin import Tool
from dify_plugin.entities.tool import ToolInvokeMessage
from dify_plugin.entities.model.message import SystemPromptMessage, UserPromptMessage

import langextract as lx
import json
from langextract import data_lib
import io
@lx.providers.router.register(r'^difyprovider', priority=10)
class DifyProviderLanguageModel(lx.core.base_model.BaseLanguageModel):
    """LangExtract provider for DifyProvider.

    This provider handles model IDs matching: ['^difyprovider']
    """

    def __init__(self, model_id: str, tool_parameters: dict[str, Any], session, **kwargs):
        """Initialize the DifyProvider provider.

        Args:
            model_id: The model identifier.
            api_key: API key for authentication.
            **kwargs: Additional provider-specific parameters.
        """
        super().__init__()
        self.model_id = model_id
        self.tool_parameters = tool_parameters
        self.session = session
        self._extra_kwargs = kwargs

    def infer(self, batch_prompts, **kwargs):
        """Run inference on a batch of prompts.

        Args:
            batch_prompts: List of prompts to process.
            **kwargs: Additional inference parameters.

        Yields:
            Lists of ScoredOutput objects, one per prompt.
        """
        for prompt in batch_prompts:
            result = self.session.model.llm.invoke(
                model_config=self.tool_parameters.get('model'),
                prompt_messages=[
                    UserPromptMessage(
                        content=prompt
                    )
                ],
                stream=False
            )
            yield [lx.core.types.ScoredOutput(score=1.0, output=result.message.content)]

class LangextractTool(Tool):
    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage]:
        # examples 提供一个例子或多个例子。例子：[{text:"文本内容", extractions:[{class:"类别", text:"提取值", attributes:{"属性名":"属性值"}}]}]
        examples = tool_parameters.get('examples')
        examples = json.loads(examples)
        examples = [
            lx.data.ExampleData(
                text=example.get('text'),
                extractions=[
                    lx.data.Extraction(
                        extraction_class=extraction.get('extraction_class'),
                        extraction_text=extraction.get('extraction_text'),
                        attributes=extraction.get('attributes', {})
                    ) for extraction in example.get('extractions')
                ]
            ) for example in examples
        ]

        config = lx.factory.ModelConfig(
            model_id="difyprovider",
            provider_kwargs=dict(
                tool_parameters=tool_parameters,
                session=self.session
            ),
        )
        model = lx.factory.create_model(config)
        response = lx.extract(
            model=model,
            text_or_documents=tool_parameters.get('text'),
            prompt_description=tool_parameters.get('prompt'),
            extraction_passes = tool_parameters.get('extraction_passes', 1),
            max_workers = tool_parameters.get('max_workers', 10),
            max_char_buffer = tool_parameters.get('max_char_buffer', 1000),
            model_id="difyprovider",
            examples=examples,
            fence_output=False,
            debug=False,
        )
        doc_dict = data_lib.annotated_document_to_dict(response)
        html_content = lx.visualize(response)
        meta={
            "file_name": "visualization.html",
            "mime_type": "text/html",
        }
        yield self.create_json_message(json=doc_dict)
        yield self.create_blob_message(blob=bytes(html_content,encoding="utf-8"), meta=meta)