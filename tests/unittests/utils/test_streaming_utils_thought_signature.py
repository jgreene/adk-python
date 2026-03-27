# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from google.adk.features._feature_registry import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.utils import streaming_utils
from google.genai import types
import pytest

_SIGNATURE_A = b"opaque-thought-signature-a"
_SIGNATURE_B = b"opaque-thought-signature-b"


def _thought_response(
    text: str,
    signature: bytes,
    finish_reason: types.FinishReason = None,
) -> types.GenerateContentResponse:
  return types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=types.Content(
                  parts=[
                      types.Part(
                          text=text,
                          thought=True,
                          thought_signature=signature,
                      )
                  ]
              ),
              finish_reason=finish_reason,
          )
      ]
  )


def _text_response(
    text: str,
    finish_reason: types.FinishReason = None,
) -> types.GenerateContentResponse:
  return types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=types.Content(parts=[types.Part(text=text)]),
              finish_reason=finish_reason,
          )
      ]
  )


def _fc_response(
    name: str,
    args: dict,
) -> types.GenerateContentResponse:
  return types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=types.Content(
                  parts=[
                      types.Part(
                          function_call=types.FunctionCall(name=name, args=args)
                      )
                  ]
              ),
              finish_reason=types.FinishReason.STOP,
          )
      ]
  )


class TestThoughtSignatureProgressiveSSE:

  @pytest.mark.asyncio
  async def test_flush_preserves_thought_signature(self):
    with temporary_feature_override(
        FeatureName.PROGRESSIVE_SSE_STREAMING, True
    ):
      aggregator = streaming_utils.StreamingResponseAggregator()

      async for _ in aggregator.process_response(
          _thought_response("Thinking...", _SIGNATURE_A)
      ):
        pass
      async for _ in aggregator.process_response(
          _text_response("Answer.", types.FinishReason.STOP)
      ):
        pass

      result = aggregator.close()
      assert result is not None
      assert len(result.content.parts) == 2
      assert result.content.parts[0].thought is True
      assert result.content.parts[0].text == "Thinking..."
      assert result.content.parts[0].thought_signature == _SIGNATURE_A

  @pytest.mark.asyncio
  async def test_multiple_chunks_uses_latest_signature(self):
    with temporary_feature_override(
        FeatureName.PROGRESSIVE_SSE_STREAMING, True
    ):
      aggregator = streaming_utils.StreamingResponseAggregator()

      async for _ in aggregator.process_response(
          _thought_response("Step 1...", _SIGNATURE_A)
      ):
        pass
      async for _ in aggregator.process_response(
          _thought_response(" Step 2...", _SIGNATURE_B)
      ):
        pass
      async for _ in aggregator.process_response(
          _text_response("Done.", types.FinishReason.STOP)
      ):
        pass

      result = aggregator.close()
      assert result is not None
      assert result.content.parts[0].thought is True
      assert result.content.parts[0].text == "Step 1... Step 2..."
      assert result.content.parts[0].thought_signature == _SIGNATURE_B

  @pytest.mark.asyncio
  async def test_signature_does_not_leak_to_regular_text(self):
    with temporary_feature_override(
        FeatureName.PROGRESSIVE_SSE_STREAMING, True
    ):
      aggregator = streaming_utils.StreamingResponseAggregator()

      async for _ in aggregator.process_response(
          _thought_response("Thinking...", _SIGNATURE_A)
      ):
        pass
      async for _ in aggregator.process_response(
          _text_response("Answer.", types.FinishReason.STOP)
      ):
        pass

      result = aggregator.close()
      assert result is not None
      assert not result.content.parts[1].thought
      assert result.content.parts[1].thought_signature is None

  @pytest.mark.asyncio
  async def test_close_preserves_thought_signature(self):
    with temporary_feature_override(
        FeatureName.PROGRESSIVE_SSE_STREAMING, True
    ):
      aggregator = streaming_utils.StreamingResponseAggregator()

      async for _ in aggregator.process_response(
          _thought_response(
              "Only thoughts.", _SIGNATURE_A, types.FinishReason.STOP
          )
      ):
        pass

      result = aggregator.close()
      assert result is not None
      assert len(result.content.parts) == 1
      assert result.content.parts[0].thought is True
      assert result.content.parts[0].thought_signature == _SIGNATURE_A


class TestThoughtSignatureNonProgressiveSSE:

  @pytest.mark.asyncio
  async def test_process_response_preserves_thought_signature(self):
    with temporary_feature_override(
        FeatureName.PROGRESSIVE_SSE_STREAMING, False
    ):
      aggregator = streaming_utils.StreamingResponseAggregator()

      async for _ in aggregator.process_response(
          _thought_response("Thinking...", _SIGNATURE_A)
      ):
        pass

      results = []
      async for r in aggregator.process_response(
          _fc_response("tool", {"x": 1})
      ):
        results.append(r)

      assert len(results) == 2
      assert results[0].content.parts[0].thought is True
      assert results[0].content.parts[0].text == "Thinking..."
      assert results[0].content.parts[0].thought_signature == _SIGNATURE_A

  @pytest.mark.asyncio
  async def test_close_preserves_thought_signature(self):
    with temporary_feature_override(
        FeatureName.PROGRESSIVE_SSE_STREAMING, False
    ):
      aggregator = streaming_utils.StreamingResponseAggregator()

      async for _ in aggregator.process_response(
          _thought_response(
              "Deep thoughts.", _SIGNATURE_A, types.FinishReason.STOP
          )
      ):
        pass

      result = aggregator.close()
      assert result is not None
      assert result.content.parts[0].thought is True
      assert result.content.parts[0].text == "Deep thoughts."
      assert result.content.parts[0].thought_signature == _SIGNATURE_A
