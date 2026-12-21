import copy
import re
import yaml
from pathlib import Path

import torch
import torch.nn as nn

from ..core import register
from ..backbone.common import FrozenBatchNorm2d
from ..misc.dist_utils import is_dist_available_and_initialized
from engine.logger_module import get_logger
from engine.backbone.hgnetv2 import StemBlock, HG_Stage, filter_loadable_state_dict
from engine.deim.hybrid_encoder import RepNCSPELAN4, ConvNormLayer_fuse, SCDown, TransformerEncoderBlock
from engine.deim.dfine_decoder import DFINETransformer
from engine.deim.srqm_dfine_decoder import SRQMDFINETransformer
from engine.extre_module.ultralytics_nn.conv import Concat, Conv
from engine.extre_module.ultralytics_nn.block import GetRGBModalityTensor, GetNPYModalityTensor
from engine.extre_module.custom_nn import RADF, GTDMoE

RED, GREEN, BLUE, RESET = "\033[91m", "\033[92m", "\033[94m", "\033[0m"
ORANGE = "\033[38;5;208m"
logger = get_logger(__name__)
__all__ = ["DEIM_MG"]

@register(force=True) # 避免因为导入导致的多次注册
class DEIM_MG(nn.Module):    
    __share__ = ['num_classes', 'eval_spatial_size']   
    def __init__(self, \
        yaml_path,    
        pretrained=None,
        decoder_type=None,
        decoder_inputs=None,
        decoder_args=None,
        decoder_remove_args=None,
        freeze_stem_only=False,  
        freeze_at=-1, 
        freeze_norm=False,   
        num_classes=80,    
        eval_spatial_size=(640, 640)
    ):
        super().__init__()
        d = yaml_load(yaml_path)
        if decoder_type is not None or decoder_inputs is not None or decoder_args or decoder_remove_args:
            # Opt-in experiment override.  Work on a private copy so cached or
            # reused architecture dictionaries and all historical configs keep
            # their original decoder definition.
            d = copy.deepcopy(d)
            if len(d.get('decoder', [])) != 1:
                raise ValueError('decoder overrides require exactly one decoder layer')
            if decoder_type is not None:
                d['decoder'][0][1] = str(decoder_type)
            if decoder_inputs is not None:
                d['decoder'][0][0] = list(decoder_inputs)
            for key in decoder_remove_args or []:
                d['decoder'][0][2].pop(str(key), None)
            if decoder_args:
                if not isinstance(d['decoder'][0][2], dict):
                    raise TypeError('decoder_args overrides require dictionary decoder arguments')
                d['decoder'][0][2].update(dict(decoder_args))
        backbone, encoder, decoder, self.save = parse_model(d, ch=3, nc=num_classes, eval_spatial_size=eval_spatial_size, verbose=True)
        self.backbone = backbone 
        self.encoder = encoder   
        self.decoder = decoder
  
        # print(self.backbone.state_dict().keys())
 
        if freeze_at >= 0:
            self._freeze_parameters(self.backbone[0])
            if not freeze_stem_only:
                for i in range(min(freeze_at + 1, len(self.stages))):
                    self._freeze_parameters(self.stages[i + 1])   

        if freeze_norm:
            self._freeze_norm(self.backbone)

        if pretrained:
            RED, GREEN, RESET = "\033[91m", "\033[92m", "\033[0m"
            try:  
                state = torch.load(pretrained, map_location='cpu')
                logger.info(f"Loaded stage1 {pretrained} HGNetV2 from local file.")

                # need_keep_key_prefix_list = ['0.*', '1.*']  
                # need_pop_key_list = []
                # for key in state.keys(): 
                #     need_pop = True
                #     for keep in need_keep_key_prefix_list: 
                #         if re.match(keep, key):
                #             need_pop = False 
                #             break
                #     if need_pop:
                #         need_pop_key_list.append(key)     
                # for key in need_pop_key_list:  
                #     state.pop(key)   
   
                filtered_state = filter_loadable_state_dict(self.backbone.state_dict(), state)  
                logger.info(RED + f'Loading Pretrained State Dict Key Names:{filtered_state.keys()}' + RESET)
  
                self.backbone.load_state_dict(filtered_state, strict=False) 
  
            except (Exception, KeyboardInterrupt) as e:  
                if (is_dist_available_and_initialized() and torch.distributed.get_rank() == 0) or (not is_dist_available_and_initialized()):
                    logger.error(f"Loading Backbone Pretrained Weight Error. Message:{str(e)}")
                exit()
    
    def forward(self, x, targets=None):  
        depth_maps = x.get("npy") if isinstance(x, dict) else None
        y = []
        for idx, m in enumerate(list(self.backbone.children()) + list(self.encoder.children())):    
            # print(idx, m.f, m.i)    
            if m.f != -1:  # if not from previous layer  
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers     
            x = m(x)  # run 
            y.append(x if m.i in self.save else None)  # save output
        
        decoder_kwargs = {}
        if getattr(self.decoder, "requires_depth_maps", False):
            decoder_kwargs["depth_maps"] = depth_maps
        x = self.decoder([y[j] for j in self.decoder.f], targets, **decoder_kwargs)
        if self.training and isinstance(x, dict):
            # DDP finds unused parameters by traversing the model return value.
            # Task-adapter predictions are also cached on their modules for the
            # criterion, but must be reachable here so their heads are not
            # incorrectly marked unused before backward.
            task_depth_outputs = []
            for module in self.modules():
                output_fn = getattr(module, "task_depth_outputs", None)
                if output_fn is None or not callable(output_fn):
                    continue
                module_outputs = output_fn()
                if module_outputs:
                    task_depth_outputs.extend(module_outputs)
            if task_depth_outputs:
                x["task_depth_aux_outputs"] = task_depth_outputs
        return x
    
    def deploy(self, ):  
        self.eval()
        for m in self.modules():     
            if hasattr(m, 'convert_to_deploy'):   
                m.convert_to_deploy() 
        return self     
    
    def _freeze_norm(self, m: nn.Module):    
        if isinstance(m, nn.BatchNorm2d):
            m = FrozenBatchNorm2d(m.num_features) 
        else:     
            for name, child in m.named_children():  
                _child = self._freeze_norm(child)
                if _child is not child:    
                    setattr(m, name, _child)   
        return m 

    def _freeze_parameters(self, m: nn.Module):
        for p in m.parameters():
            p.requires_grad = False 

   
def yaml_load(file="data.yaml", append_filename=False):  
    """
    Load YAML data from a file.  
    
    Args:
        file (str, optional): File name. Default is 'data.yaml'. 
        append_filename (bool): Add the YAML filename to the YAML dictionary. Default is False.

    Returns:
        (dict): YAML data and file name.   
    """   
    assert Path(file).suffix in {".yaml", ".yml"}, f"Attempting to load non-YAML file {file} with yaml_load()"
    with open(file, errors="ignore", encoding="utf-8") as f:     
        s = f.read()  # string   

        # Remove special characters 
        if not s.isprintable():
            s = re.sub(r"[^\x09\x0A\x0D\x20-\x7E\x85\xA0-\uD7FF\uE000-\uFFFD\U00010000-\U0010ffff]+", "", s)
   
        # Add YAML filename to dict and return
        data = yaml.safe_load(s) or {}  # always return a dict (yaml.safe_load() may return None for empty files)
        if append_filename:
            data["yaml_file"] = str(file)
        return data
   
def parse_module(d, i, f, m, args, ch, nc=None, eval_spatial_size=None):
    import ast
    import contextlib

    if m == 'node_mode':
        m = d[m]
        if args and args[0] == 'head_channel':
            args[0] = int(d['head_channel'])
    name = m
    m = getattr(nn, name[3:]) if name.startswith('nn.') else globals().get(name)
    if m is None:
        raise ValueError(f"Unknown model module: {name}")

    if isinstance(args, list):
        for j, a in enumerate(args):
            if isinstance(a, str):
                with contextlib.suppress(ValueError, SyntaxError):
                    args[j] = locals()[a] if a in locals() else ast.literal_eval(a)

    if m in {StemBlock, HG_Stage}:
        c1, cmid, c2 = ch[f], args[0], args[1]
        args = [c1, cmid, c2, *args[2:]]
    elif m in {RepNCSPELAN4, ConvNormLayer_fuse, SCDown, Conv}:
        c1, c2 = ch[f], args[0]
        args = [c1, c2, *args[1:]]
    elif m is TransformerEncoderBlock:
        c2 = ch[f]
        args = [c2, *args]
    elif m is Concat:
        c2 = sum(ch[j] for j in f)
    elif m in {RADF, GTDMoE}:
        c1 = [ch[j] for j in f]
        c2 = args[0]
        args = [c1, c2, *args[1:]]
    elif m in {GetRGBModalityTensor, GetNPYModalityTensor}:
        c2 = 3 if m is GetRGBModalityTensor else 1
    elif m in {DFINETransformer, SRQMDFINETransformer}:
        c2 = ch[-1]
        args['feat_channels'] = [ch[j] for j in f]
        args['num_classes'] = nc
        args['eval_spatial_size'] = eval_spatial_size
    else:
        c2 = ch[f]

    module = m(**args) if isinstance(args, dict) else m(*args)
    module.np = sum(x.numel() for x in module.parameters())
    module.i, module.f, module.type = i, f, str(m)[8:-2].replace('__main__.', '')
    return module, c2, module.type, args


def parse_model(d, ch, nc, eval_spatial_size, verbose=True):     
    if verbose:     
        logger.info(ORANGE + f"{'':>3}{'from':>10}{'params':>10}  {'module':<60}{'arguments':<30}" + RESET)
    layer_index, ch = 0, [ch]
    backbone_layers, encoder_layers, decoder_model, save, c2 = [], [], None, [], ch[-1]  # layers, savelist, ch out

    if verbose: 
        logger.info(BLUE + "-"*40 + "BackBone" + "-"*40 + RESET)
    for f, m, args in d["backbone"]:
        
        m_, c2, t, args = parse_module(d, layer_index, f, m, args, ch, eval_spatial_size=eval_spatial_size)

        if verbose:
            logger.info(ORANGE + f"{layer_index:>3}{str(f):>10}{m_.np:10.0f}  {t:<60}{str(args):<30}" + RESET)  # print   
        
        save.extend(x % layer_index for x in ([f] if isinstance(f, int) else f) if x != -1)  # append to savelist 
        backbone_layers.append(m_)  
        if layer_index == 0:
            ch = []     
        ch.append(c2)
 
        layer_index += 1
    
    if verbose:   
        logger.info(BLUE + "-"*40 + "Enchoder" + "-"*40 + RESET)
    for f, m, args in d["encoder"]:
        
        m_, c2, t, args = parse_module(d, layer_index, f, m, args, ch, eval_spatial_size=eval_spatial_size)

        if verbose:
            logger.info(ORANGE + f"{layer_index:>3}{str(f):>10}{m_.np:10.0f}  {t:<60}{str(args):<30}" + RESET)  # print
        
        save.extend(x % layer_index for x in ([f] if isinstance(f, int) else f) if x != -1)  # append to savelist
        encoder_layers.append(m_)   
        ch.append(c2)

        layer_index += 1     
    
    if verbose:   
        logger.info(BLUE + "-"*40 + "Decoder" + "-"*40 + RESET)
    for f, m, args in d["decoder"]:
     
        m_, c2, t, args = parse_module(d, layer_index, f, m, args, ch, nc, eval_spatial_size) 
   
        if verbose:
            logger.info(ORANGE + f"{layer_index:>3}{str(f):>10}{m_.np:10.0f}  {t:<60}{str(args):<30}" + RESET)  # print
     
        save.extend(x % layer_index for x in ([f] if isinstance(f, int) else f) if x != -1)  # append to savelist  
        decoder_model = m_
        ch.append(c2)
    
    # print(ch)
    return nn.Sequential(*backbone_layers), nn.Sequential(*encoder_layers), decoder_model, sorted(save)  
