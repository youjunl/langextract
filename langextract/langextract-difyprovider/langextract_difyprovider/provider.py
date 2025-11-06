"""Provider implementation for DifyProvider."""

import os
import langextract as lx
from dify_plugin.entities.model.message import UserPromptMessage


@lx.providers.router.registry(r'^difyprovider', priority=10)
class DifyProviderLanguageModel(lx.inference.BaseLanguageModel):
    """LangExtract provider for DifyProvider.

    This provider handles model IDs matching: ['^difyprovider']
    """

    def __init__(self, model_id: str, api_key: str = None, **kwargs):
        """Initialize the DifyProvider provider.

        Args:
            model_id: The model identifier.
            api_key: API key for authentication.
            **kwargs: Additional provider-specific parameters.
        """
        super().__init__()
        self.model_id = model_id
        self.api_key = api_key or os.environ.get('DIFYPROVIDER_API_KEY')

        # self.client = YourClient(api_key=self.api_key)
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
            # result = self.client.generate(prompt, **kwargs)
            # result = f"Mock response for: {prompt[:50]}..."
            result = self.session.model.llm.invoke(
                model_config=kwargs.get('model'),
                prompt_messages=[
                    UserPromptMessage(
                        content=prompt
                    )
                ],
                stream=False
            )


            yield [lx.inference.ScoredOutput(score=1.0, output=result)]
