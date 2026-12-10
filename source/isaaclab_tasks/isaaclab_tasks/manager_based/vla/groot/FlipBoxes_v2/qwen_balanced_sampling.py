"""Balance existing coordinator training classes without creating demonstrations."""
from collections import Counter
import json


def supervision_class(sample):
    answers = [message['value'] for message in sample['conversations'] if message['from'] == 'gpt']
    if len(answers) != 1:
        raise ValueError('Balanced sampling requires exactly one supervised answer')
    answer = json.loads(answers[0])
    if answer['schema'] == 'flipboxes_completion_v1':
        return f'completion:{bool(answer["task_complete"])}'
    if answer['schema'] != 'flipboxes_vlm_approach_v3':
        raise ValueError('Unsupported coordinator schema for balanced sampling')
    status = answer['barcode_status']
    if status not in ('side_visible', 'down_hidden', 'up'):
        raise ValueError(f'Unsupported barcode status: {status}')
    if status == 'side_visible':
        return 'side:' + '/'.join(answer['targets'][agent]['target_key'] for agent in ('north', 'south'))
    return status


def class_weights(samples, *, power=1.0):
    """Return tempered inverse-frequency weights.

    ``power=1`` gives equal expected mass to every supervision class.  Values
    between zero and one preserve some of the observed class-frequency ratio,
    which avoids over-correcting classes represented by only a few physical
    images.
    """
    power = float(power)
    if not 0.0 <= power <= 1.0:
        raise ValueError('Balance power must be in [0, 1]')
    labels = [supervision_class(sample) for sample in samples]
    if not labels:
        raise ValueError('No training samples')
    counts = Counter(labels)
    return [counts[label] ** (-power) for label in labels], dict(counts)


def install_balanced_sampler(trainer_class, *, power=1.0):
    """Install only in this training process; return the original method for restoration."""
    import torch
    original = trainer_class._get_train_sampler

    def sampler(self, train_dataset=None):
        if self.args.world_size != 1:
            raise ValueError('This coordinator sampler is restricted to single-GPU training')
        dataset = self.train_dataset if train_dataset is None else train_dataset
        samples = dataset.list_data_dict
        if len(samples) != len(dataset):
            raise ValueError('Packed datasets require a different sampler')
        weights, counts = class_weights(samples, power=power)
        print('FLIPBOXES_BALANCED_SAMPLING ' + json.dumps(dict(
            unique_sft_samples=len(samples), num_draws_per_epoch=len(samples),
            class_counts=counts, balance_power=float(power), replacement=True,
            scope='Training examples only; no new physical demonstrations or development examples')), flush=True)
        return torch.utils.data.WeightedRandomSampler(weights, num_samples=len(samples), replacement=True)

    trainer_class._get_train_sampler = sampler
    return original
