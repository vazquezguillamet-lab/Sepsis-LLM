import torch
from torch import optim
from models._base_mm import BaseMM
from utils.types_ import *
import lightning as L
import numpy as np
from sklearn import metrics


class experiment(L.LightningModule):
    def __init__(self,
                 base_model: BaseMM,
                 params: dict,
                 all_params: dict) -> None:
        super(experiment, self).__init__()
        self.save_hyperparameters(all_params)

        self.model = base_model
        self.params = params
        self.all_params = all_params
        self.curr_device = None

        self.eval_step_y_true = []
        self.eval_step_y_prob = []
        self.test_y_true = None
        self.test_y_prob = None

    def forward(self, input, **kwargs) -> Tensor:
        return self.model(input, **kwargs)

    def training_step(self, batch, batch_idx):
        self.curr_device = batch["label"].device

        results = self.forward(batch, current_epoch=self.current_epoch)
        train_loss = self.model.loss_function(results,
                                              targets=batch["label"],
                                              modality_mask=batch["modality_mask"],
                                              batch_idx=batch_idx,
                                              epoch_idx=self.current_epoch)

        self.log_dict({key: val.item() for key, val in train_loss.items()}, sync_dist=True, prog_bar=True)

        return train_loss['loss']

    def on_train_start(self):
        params = self.all_params['model_params']
        params.update(self.all_params['data_params'])
        params.update(self.all_params['exp_params'])
        self.logger.log_hyperparams(params=params)

    def _log_multiclass(self, AUROCs, AUPRCs):
        self.log('SS_auroc', AUROCs[0], prog_bar=True)
        self.log('SS_auprc', AUPRCs[0], prog_bar=True)
        self.log('RS_auroc', AUROCs[1], prog_bar=True)
        self.log('RS_auprc', AUPRCs[1], prog_bar=True)
        self.log('RR_auroc', AUROCs[2], prog_bar=True)
        self.log('RR_auprc', AUPRCs[2], prog_bar=True)

    def _eval_auc(self, y_true, y_prob):
        """ Compute AUROC and AUPRC, ensuring no NaN values exist """

        valid_idx = ~np.isnan(y_prob)
        y_true = y_true[valid_idx]
        y_prob = y_prob[valid_idx]

        y_prob = np.clip(y_prob, 0, 1)

        # Compute AUROC/AUPRC safely
        fpr, tpr, _ = metrics.roc_curve(y_true, y_prob)
        auroc = metrics.auc(fpr, tpr)
        precision, recall, _ = metrics.precision_recall_curve(y_true, y_prob)
        auprc = metrics.auc(recall, precision)

        return auroc, auprc

    def _multiclass_auc(self, y_true, y_prob):
        AUROCs, AUPRCs = [], []
        for label in range(y_prob.shape[1]):
            gt = (y_true == label).astype(int).reshape((-1,))
            prob = y_prob[:, label]
            auroc, auprc = self._eval_auc(gt, prob)
            AUROCs.append(auroc)
            AUPRCs.append(auprc)
        return AUROCs, AUPRCs

    def _eval_cosine(self, features):
        z_MM, z_UMs = features[0], features[1:]
        z_MM = z_MM / (z_MM.norm(dim=-1, keepdim=True) + 1e-8)  # Avoid division by zero
        z_UMs = torch.stack([z / (z.norm(dim=-1, keepdim=True) + 1e-8) for z in z_UMs], dim=0)  # Shape: (num_modalities, batch_size, embed_dim)
        sim = torch.sum(z_MM.unsqueeze(0) * z_UMs, dim=-1).mean()
        return sim

    def _shared_eval_step(self, batch, batch_idx, prefix=None):
        self.curr_device = batch["label"].device

        results = self.forward(batch, current_epoch=self.current_epoch)
        val_loss = self.model.loss_function(results,
                                            targets=batch["label"],
                                            modality_mask=batch["modality_mask"],
                                            batch_idx=batch_idx,
                                            epoch_idx=self.current_epoch)

        out = self.model.predict_proba(batch, current_epoch=self.current_epoch)
        y_prob = torch.stack(out, dim=2) if type(out) == list else out

        self.eval_step_y_prob.append(y_prob)
        self.eval_step_y_true.append(batch["label"])

        self.log_dict({"{}".format(prefix) + f"_{key}": val.item() for key, val in val_loss.items()},
                      sync_dist=True,
                      prog_bar=True)

    def _shared_on_eval_epoch_end(self, prefix=None):
        y_true = torch.cat(self.eval_step_y_true, dim=0).cpu().numpy()
        y_probs = torch.cat(self.eval_step_y_prob, dim=0).cpu().numpy()
        if len(y_probs.shape) != 3:
            y_probs = np.reshape(y_probs, (-1, y_probs.shape[1], 1))

        for j in range(y_probs.shape[2]):
            y_prob = y_probs[:, :, j]

            # if multiclass
            n_classes = y_prob.shape[1]
            if n_classes > 1:
                if prefix == 'test':
                    AUROCs, AUPRCs = self._multiclass_auc(y_true, y_prob)
                    self._log_multiclass(AUROCs, AUPRCs)
                y_prob = 1 - y_prob[:, 0]
                y_true = (y_true > 0).astype(int).reshape((-1,))

            if prefix == 'test' and j == 0:
                self.test_y_true = np.asarray(y_true).reshape(-1)
                self.test_y_prob = np.asarray(y_prob).reshape(-1)

            auroc, auprc = self._eval_auc(y_true, y_prob)
            self.eval_step_y_true.clear()
            self.eval_step_y_prob.clear()
            if j == 0:
                self.log('{}_auroc'.format(prefix), auroc, prog_bar=True)
                self.log('{}_auprc'.format(prefix), auprc, prog_bar=True)
                if prefix == 'val':
                    break
            else:
                self.log('{}_auroc_mod{}'.format(prefix, j), auroc, prog_bar=True)
                self.log('{}_auprc_mod{}'.format(prefix, j), auprc, prog_bar=True)

    def validation_step(self, batch, batch_idx):
        self._shared_eval_step(batch, batch_idx, prefix='val')

    def on_validation_epoch_end(self) -> None:
        self._shared_on_eval_epoch_end(prefix='val')

    def test_step(self, batch, batch_idx):
        self._shared_eval_step(batch, batch_idx, prefix='test')

    def on_test_epoch_end(self) -> None:
        self._shared_on_eval_epoch_end(prefix='test')

    def configure_optimizers(self):
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()),
                               lr=self.params['LR'],
                               weight_decay=self.params['weight_decay'])
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=self.params['scheduler_gamma'])
        return [optimizer], [scheduler]
