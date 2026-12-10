"""Qwen visual checks followed by Qwen's handoff decision, bound to the caller's stage."""
import base64
import io
import json
import re
import urllib.request

import numpy as np
from PIL import Image, ImageOps

from .qwen_coordinator import QwenCoordinator, validate_decision
from .task_contract import SCHEMA

BELT_CROP = (175,201,270,252)
# Focus on the south grippers and central cargo. The wider view included
# north-arm parts, which caused a false contact report for the cylinder.
SOUTH_CROP = (135,120,305,252)
INSPECTION_CROPS = {"object":(195,142,260,201),"cover":(185,274,270,358)}
QUESTIONS = {
    "object_centered": "Is a solid white cargo object resting near the middle of this black conveyor segment, with visible belt space to both its left and right?",
    "object_stable": "Is a solid white cargo object present in both views of this same belt segment, with unchanged position and orientation?",
    "south_clear": "Are all visible gripper fingers separated from the solid white object, with no finger touching it?",
}


def visual_boolean(answer):
    match = re.match(r"^\s*(yes|no|unknown)\b",answer,re.I)
    return {"yes":True,"no":False,"unknown":"unknown"}.get(match.group(1).lower(),"unknown") if match else "unknown"


def json_document(answer):
    text = answer.strip()
    if text.startswith("```json\n") and text.endswith("\n```"):
        text = text[len("```json\n"):-len("\n```")]
    return json.loads(text)


class HandoffQwenCoordinator(QwenCoordinator):
    """Keep existing inspection/dispatch calls; decompose only object handoff.

    Fixed image regions refer to the standard 448px north camera and never use
    simulator object poses. They are visual aids, not a metric centering test;
    the collection's independent physical placement/contact audit remains required.
    The model supplies all visual evidence and the final decision. Protocol IDs
    belong to the synchronous caller and are checked again before accepting a reply.
    """
    def __init__(self, endpoint, model, *, handoff_endpoint, handoff_model, timeout=120, inspect_crops=False,
                 object_endpoint=None,object_model=None,object_closeup=False,cover_closeup=False,
                 object_references=None,object_references_sha256=None):
        super().__init__(endpoint,model,timeout)
        self.handoff_endpoint,self.handoff_model = handoff_endpoint,handoff_model
        self.last_audit = None
        self.inspect_crops = inspect_crops
        if (object_closeup or cover_closeup) and not inspect_crops:
            raise ValueError("Closeup requires independent outline inspection")
        self.object_closeup = bool(object_closeup)
        self.cover_closeup = bool(cover_closeup)
        if bool(object_endpoint) != bool(object_model):
            raise ValueError("Object inspection endpoint and model must be supplied together")
        self.object_endpoint,self.object_model = object_endpoint,object_model
        self.object_references = None
        if bool(object_references) != bool(object_references_sha256):
            raise ValueError("Object references require an explicitly pinned manifest SHA256")
        if object_references:
            if not inspect_crops or not object_endpoint:
                raise ValueError("Object references require independent initial object classification")
            from .object_references import ObjectOutlineReferences
            self.object_references = ObjectOutlineReferences(object_references,object_references_sha256)

    def _request(self,messages,max_tokens=200,*,endpoint=None,model=None):
        body = dict(model=model or self.handoff_model,temperature=0,max_tokens=max_tokens,messages=messages)
        request = urllib.request.Request(endpoint or self.handoff_endpoint,data=json.dumps(body).encode(),
                                         headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(request,timeout=self.timeout) as response:
            return json.load(response)["choices"][0]["message"]["content"]

    @staticmethod
    def _image(pixels,crop):
        array = np.asarray(pixels)
        if array.dtype!=np.uint8 or array.shape!=(448,448,3):
            raise ValueError("Handoff crops require the standard 448x448 north RGB camera")
        buffer = io.BytesIO()
        ImageOps.pad(Image.fromarray(array).crop(crop),(448,448)).save(buffer,format="PNG")
        return {"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode()}}

    def decide(self,images,memory,*,frame,previous_images=None,elapsed_seconds=None):
        self.last_audit = None
        if memory.phase=="inspect" and self.inspect_crops:
            return self._inspect(images,memory,frame=frame)
        if memory.phase!="verify_object":
            return super().decide(images,memory,frame=frame,previous_images=previous_images,elapsed_seconds=elapsed_seconds)
        if frame<=self.last_frame:
            raise ValueError("Qwen needs a fresh post-manipulation image")
        if previous_images is None or elapsed_seconds is None or elapsed_seconds<=0:
            raise ValueError("Object handoff requires real earlier/current observations")
        episode_id,stage_id = memory.episode_id,memory.stage_id
        evidence = {key:"unknown" for key in ("matching_shapes","object_centered","object_stable","south_clear","cover_seated","all_clear")}
        answers = {}
        for key,question in QUESTIONS.items():
            crop = SOUTH_CROP if key=="south_clear" else BELT_CROP
            content = []
            if key=="object_stable":
                content.extend([{"type":"text","text":f"earlier, {elapsed_seconds:.2f} seconds ago"},
                                self._image(previous_images["external_north"],crop)])
            content.extend([{"type":"text","text":"current"},self._image(images["external_north"],crop),
                            {"type":"text","text":question}])
            answer = self._request([{"role":"system","content":"Answer from visible evidence. Begin with yes, no, or unknown, then explain briefly."},
                                    {"role":"user","content":content}],130)
            answers[key] = answer
            evidence[key] = visual_boolean(answer)
        # This final decision is another actual Qwen response. Never substitute
        # approve for a wait/reject merely because the evidence fields are true.
        reasoner = self._request([{"role":"system","content":
            "Decide the object handoff from the visual findings supplied below. The three requirements are: "
            "object_centered=true, object_stable=true, south_clear=true. Approve only when all three hold. "
            "Use wait for unknown evidence and reject for a failed requirement. This decision starts the north team's cover work. "
            'Return only JSON with exactly decision (approve/wait/reject) and reason (a short string).'},
            {"role":"user","content":json.dumps(dict(phase="verify_object",visual_evidence={key:evidence[key] for key in QUESTIONS},
                visual_explanations=answers,memory=dict(ready=memory.ready,clear=memory.clear,done=memory.done)))}])
        proposal = json_document(reasoner)
        if not isinstance(proposal,dict) or set(proposal)!={"decision","reason"}:
            raise ValueError("Invalid Qwen handoff decision format")
        if (memory.episode_id,memory.stage_id,memory.phase)!=(episode_id,stage_id,"verify_object"):
            raise ValueError("Stale Qwen response")
        result = validate_decision(dict(schema=SCHEMA,stage_id=stage_id,object_shape="unknown",cover_shape="unknown",
                                        evidence=evidence,**proposal),memory)
        self.last_frame = frame
        self.last_audit = dict(model=self.handoff_model,protocol_stage_source="caller_bound_request",frame=frame,
                               visual_answers=answers,decision_answer=reasoner,
                               fixed_north_camera_crops=dict(belt=BELT_CROP,south=SOUTH_CROP))
        return result

    def _inspect(self,images,memory,*,frame):
        if frame<=self.last_frame:
            raise ValueError("Qwen needs a fresh post-manipulation image")
        identity = memory.episode_id,memory.stage_id,memory.phase
        for role in ("object","cover"):
            if getattr(self,f"{role}_closeup") and f"{role}_inspection" not in images:
                raise ValueError(f"{role.capitalize()} closeup inspection requires its camera")
        answers,shapes = {},{}
        visual_inputs = {}
        for role,crop in INSPECTION_CROPS.items():
            camera = "external_north"
            if getattr(self,f"{role}_closeup"):
                camera,crop = f"{role}_inspection",(0,0,448,448)
            visual_inputs[role] = dict(camera=camera,crop=crop)
            feature = ("the upper horizontal face of the solid white object" if role=="object"
                       else "the hollow opening of the white cover")
            question = ("Identify the 2D outline of "+feature+". Ignore vertical side faces, robots and background. "
                        "Is that outline a triangle, rectangle, circle, or unknown? Return only JSON with outline "
                        "and a short explanation of the visible boundary.")
            messages = [{"role":"user","content":[self._image(images[camera],crop),
                                                    {"type":"text","text":question}]}]
            routing = dict(endpoint=self.object_endpoint,model=self.object_model) if role=="object" and self.object_endpoint else {}
            if role=="object" and self.object_references is not None:
                messages = self.object_references.prefix(episode_id=memory.episode_id,
                    model=self.object_model,question=question)+messages
            answer = self._request(messages,180,**routing)
            value = json_document(answer)
            if not isinstance(value,dict) or value.get("outline") not in ("triangle","rectangle","circle","unknown"):
                raise ValueError("Invalid Qwen outline classification")
            if not isinstance(value.get("explanation"),str) or not value["explanation"].strip():
                raise ValueError("Qwen outline classification needs visible evidence")
            answers[role] = answer
            shapes[role] = "cylinder" if value["outline"]=="circle" else value["outline"]
        answer = self._request([{"role":"system","content":
            "Decide whether the solid object and hollow cover have matching footprints from the two visual findings. "
            "Approve only when both known shapes match. Reject different known shapes and wait for unknown outlines. "
            'Return only JSON with exactly decision (approve/wait/reject), matching_shapes (true/false/"unknown"), '
            "and reason (a short explanation)."},
            {"role":"user","content":json.dumps(dict(phase="inspect",visual_shapes=shapes,visual_findings=answers))}])
        proposal = json_document(answer)
        if not isinstance(proposal,dict) or set(proposal)!={"decision","matching_shapes","reason"}:
            raise ValueError("Invalid Qwen shape matching decision")
        if (memory.episode_id,memory.stage_id,memory.phase)!=identity:
            raise ValueError("Stale Qwen response")
        evidence = {key:"unknown" for key in ("matching_shapes","object_centered","object_stable","south_clear","cover_seated","all_clear")}
        evidence["matching_shapes"] = proposal["matching_shapes"]
        result = validate_decision(dict(schema=SCHEMA,stage_id=identity[1],object_shape=shapes["object"],
            cover_shape=shapes["cover"],evidence=evidence,decision=proposal["decision"],reason=proposal["reason"]),memory)
        self.last_frame = frame
        self.last_audit = dict(model=self.handoff_model,protocol_stage_source="caller_bound_request",frame=frame,
                              visual_answers=answers,decision_answer=answer,visual_inputs=visual_inputs,
                              fixed_north_camera_crops={role:item["crop"] for role,item in visual_inputs.items()
                                                       if item["camera"]=="external_north"},
                              visual_models=dict(object=self.object_model or self.handoff_model,cover=self.handoff_model))
        if self.object_references is not None:
            self.last_audit["object_references"] = self.object_references.audit
        return result
