from helper import *
from model import GCNModel
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from scipy import interpolate
from dataloader import RotatE_TrainDataset
from tqdm import tqdm
import lightgbm as lgb

class Runner(object):
	def __init__(self,params):
		"""
		Constructor of the runner class

		Parameters
		----------
		params:         List of hyper-parameters of the model

		Returns
		-------
		Creates computational graph and optimizer

		"""
		self.p = params
		self.data = {}
		self.label={}
		self.train_pred ={}
		self.test_pred = {}
		self.num_entities = None
		self.logger = get_logger(self.p.name, self.p.log_dir, self.p.config_dir)

		self.logger.info(vars(self.p))
		print(vars(self.p))
		if self.p.gpu != '-1' and torch.cuda.is_available():
			self.device = torch.device('cuda')
			torch.cuda.set_rng_state(torch.cuda.get_rng_state())
			torch.backends.cudnn.deterministic = True
		else:
			self.device = torch.device('cpu')
		self.load_data()

	def get_num_entities(self,full_triplets):
		"""从合并后的三元组列表中准确统计实体数量"""
		# 提取所有头尾实体（假设三元组格式为 (src, rel, dst, label)）
		all_entities = set()
		for triplet in full_triplets:
			src = triplet[0]
			dst = triplet[2]
			all_entities.update({src, dst})
		return len(all_entities)

	def get_num_relation(self,full_triplets):
		"""从合并后的三元组列表中准确统计实体数量"""
		# 提取所有头尾实体（假设三元组格式为 (src, rel, dst, label)）
		all_relation = set()
		for triplet in full_triplets:
			all_relation.update({triplet[1]})
		return len(all_relation)

	def load_data(self):
		full_triplets = []
		label_map = {'train': 1 , 'neg_train': 0 }
		for split in ['train','neg_train']:
			dir = '../data/{}/{}.txt'.format(self.p.dataset, split)
			triplets = read_triplets(dir)
			labeled_triplets = [(*t,label_map[split]) for t in triplets]
			full_triplets.extend(labeled_triplets)

		self.num_entities = self.get_num_entities(full_triplets)
		self.num_relaiton = self.get_num_relation(full_triplets)
		np.random.shuffle(full_triplets)
		self.k_folds = np.array_split(full_triplets, 5)  # 划分为5份


	def add_model(self):
		model = GCNModel(self.p , self.num_entities, self.num_relaiton)
		model.to(self.device)
		return model

	def add_optimizer(self, parameters):

		return torch.optim.Adam(parameters, lr=self.p.lr, weight_decay=self.p.l2)

	def add_trans_opt(self,parameters):

		return torch.optim.Adam(
			filter(lambda p: p.requires_grad, parameters),
			lr=self.p.lr
		)
	def _init_model(self):
		"""每fold开始时重新初始化模型"""
		self.model = self.add_model()
		self.optimizer = self.add_optimizer(self.model.parameters())
		self.trans_opt = self.add_trans_opt(self.model.parameters())

	def prepare_fold_data(self, fold_idx):
		test_data = self.k_folds[fold_idx]
		train_data = [t for i, fold in enumerate(self.k_folds)
						  if i != fold_idx for t in fold]
		def split_features_labels(data):
			triplets = [list(map(int, d[:3])) for d in data]
			similarity = [d[3] for d in data]
			labels = [int(d[4]) for d in data]
			return triplets,labels , similarity

		# 生成训练集Data
		train_triplets,train_labels,train_sim= split_features_labels(train_data)

		#Trans Dataloader generate Trans Data
		self.train_dataloader = DataLoader(
			RotatE_TrainDataset(train_triplets,train_labels, self.num_relaiton , self.num_entities),
			batch_size=self.p.batch_size,
			shuffle=True,
			num_workers=self.p.num_workers,
			collate_fn=RotatE_TrainDataset.collate_fn
		)


		self.data['train'], self.label['train'] = create_graph(
			num_entities=self.num_entities,
			num_relation = self.num_relaiton,
			triplets=train_triplets,
			feature_dim=self.p.init_dim,
			mode='train',
			lbl_smooth = self.p.lbl_smooth,
			labels = train_labels,
			similarity = train_sim
		)
		test_triplets, test_labels, test_sim = split_features_labels(test_data)
		# 生成验证集Data
		self.data['test'], self.label['test'] = create_graph(
			num_entities=self.num_entities,
			num_relation=self.num_relaiton,
			triplets=test_triplets,
			feature_dim=self.p.init_dim,
			mode='test',
			lbl_smooth=self.p.lbl_smooth,
			labels = test_labels,
			similarity = test_sim
		)
		# 设备转移
		self.data['train'] = self.data['train'].to(self.device)
		self.label['train'] = self.label['train'].to(self.device)
		self.data['test'] = self.data['test'].to(self.device)
		self.label['test'] = self.label['test'].to(self.device)

	def get_embed(self ,x ,edge_index , edge_pos_index , edge_type,edge_sim , label):
		self.model.eval()
		fused_embedding , _ = self.model(x , edge_pos_index, edge_type,edge_sim)
		src_emb, dst_emb = fused_embedding[edge_index[0]], fused_embedding[edge_index[1]]
		return torch.cat([src_emb,dst_emb] , dim = 1)

	def evaluate_fold(self, x ,edge_index , edge_pos_index, edge_type,edge_sim , label):
		"""验证集评估"""
		self.model.eval()
		with torch.no_grad():
			#self.test_pred = classifier_model.predict_proba(self.get_embed(x ,edge_index , edge_pos_index, edge_type,edge_sim , label).cpu().numpy())[:,1]
			fused_embedding, multi_embedding = self.model(x, edge_pos_index, edge_type, edge_sim)
			#self.test_pred = torch.sigmoid(self.model.decode(fused_embedding , edge_index))
			self.test_pred = self.model.classifier(fused_embedding , edge_index)


	def run_epoch(self , epoch ,x ,edge_index , edge_pos_index , edge_type ,edge_sim, label):
		self.model.train()
		losses = []
		self.optimizer.zero_grad()
		fused_embedding , multi_embedding= self.model(x, edge_pos_index, edge_type,edge_sim)
		contrastive_loss1 = self.model.contrastive_Loss(multi_embedding[1],multi_embedding[0])
		contrastive_loss2 = self.model.contrastive_Loss(multi_embedding[1],multi_embedding[2])
		#self.train_pred =torch.sigmoid(self.model.decode(fused_embedding , edge_index))
		self.train_pred =self.model.classifier(fused_embedding , edge_index)
		loss = self.model.loss(self.train_pred , label)
		loss = loss + 0.5 * contrastive_loss1 + 0.5*contrastive_loss2
		loss.backward()
		self.optimizer.step()
		losses.append(loss.item())
		loss = np.mean(losses)

		self.logger.info('[Epoch:{}]:  Training Loss:{:.4}\n'.format(epoch, loss))
		return loss


	def early_stopping(self , epoch ,x ,edge_index , edge_pos_index , edge_type,edge_sim , label):
		self.model.eval()
		with torch.no_grad():
			fused_embedding, _ = self.model(x, edge_pos_index, edge_type,edge_sim)
			pred = torch.sigmoid(self.model.decode(fused_embedding , edge_index))
			predicted = (pred > 0.5).float()
			label = label>0.5
			acc = accuracy_score(label.cpu().numpy(), predicted.cpu().numpy())
		return acc
	def trans_epoch(self, optimizer, dataloader , epoch_idx):
		self.model.train()

		for idx , batch_data in enumerate(tqdm(dataloader , desc=f"Epoch {epoch_idx+1}")):
			samples , labels = batch_data


			optimizer.zero_grad()
			pos_mask = (labels == 1)
			neg_mask = (labels == 0)
			pos_samples = samples[pos_mask]
			neg_samples = samples[neg_mask]
			head_pos, relation_pos, tail_pos = pos_samples[:, 0].to(self.device), pos_samples[:, 1].to(self.device), pos_samples[:, 2].to(self.device)
			head_neg, relation_neg, tail_neg = neg_samples[:, 0].to(self.device), neg_samples[:, 1].to(self.device), neg_samples[:, 2].to(self.device)
			pos_score = self.model.RotatE(head_pos,relation_pos,tail_pos)
			neg_score = self.model.RotatE(head_neg,relation_neg,tail_neg)
			min_batch = min(pos_score.size(0),neg_score.size(0))
			loss = self.model.rotate_loss(pos_score[:min_batch],neg_score[:min_batch])
			loss.backward()
			optimizer.step()


	def fit(self):
		"""
		Function to run training and evaluation of model

		Parameters
		----------

		Returns
		-------
		"""
		save_dir = os.path.join('./checkpoints', self.p.name)  # 只创建目录
		save_path = os.path.join(save_dir, 'model_save.pth')  # 具体的文件路径
		# 确保目录存在
		if not os.path.exists(save_dir):
			os.makedirs(save_dir)
			print(f"The directory {save_dir} did not exist, but has now been created.")
		else:
			print(f"The directory {save_dir} already exists.")

		if self.p.restore:
			self.load_model(save_path)
			self.logger.info('Successfully Loaded previous model')

		cv_y_trues = []
		cv_y_scores = []

		fold_metrics = {
			'fpr': [None] * self.p.nfold,
			'tpr': [None] * self.p.nfold,
			'roc_auc': [None] * self.p.nfold,
			'accuracy': [None] * self.p.nfold,
			'recall': [None] * self.p.nfold,
			'f1': [None] * self.p.nfold,
			'precision': [None] * self.p.nfold,
			'ap_score': [None] * self.p.nfold,
			'specificity':[None] * self.p.nfold,
			'mcc': [None] * self.p.nfold
		}

		for fold in range(self.p.nfold):
			Fold_train_loss = []
			print(f"\n=== Fold {fold + 1}/5 ===")
			self.prepare_fold_data(fold)
			self._init_model()
			best_acc = 0
			early_stop_counter = 0
			#split train val
			self.data['train'].edge_index, val_edge , self.label['train'] , val_label = split_val(0.8,self.data['train'].edge_index,self.label['train'])
			for epoch in range(self.p.trans_epoch):
				self.trans_epoch(self.trans_opt, self.train_dataloader , epoch)


			for epoch in range(self.p.max_epochs):
				train_loss = self.run_epoch(epoch=epoch,
											x=self.data['train'].x,
											edge_index=self.data['train'].edge_index,
											edge_pos_index= self.data['train'].edge_pos_index,
											edge_type = self.data['train'].edge_type,
											edge_sim = self.data['train'].edge_sim,
											label=self.label['train'])
				train_pred_label = self.train_pred > 0.5
				temp_label = self.label['train'] > 0.5
				train_acc = accuracy_score(train_pred_label.cpu().numpy() , temp_label.cpu().numpy())
				print("Epoch:",epoch,"Train Loss:",train_loss , "Train Acc:", train_acc)
				Fold_train_loss.append(train_loss)
				val_acc = self.early_stopping(epoch=epoch,
											x=self.data['train'].x,
											edge_index=val_edge,
											edge_pos_index=	self.data['train'].edge_pos_index,
											edge_type = self.data['train'].edge_type,
											edge_sim=self.data['train'].edge_sim,
											label=val_label)
				# === Early Stopping ===
				if val_acc > best_acc:
					best_acc = val_acc
					early_stop_counter = 0
				else:
					early_stop_counter += 1
				if early_stop_counter >= self.p.patience:
					self.logger.info(f'Early stopping triggered at epoch {epoch}')
					break
				# === Early Stopping ===

			plt_loss(Fold_train_loss)
			self.evaluate_fold(x=self.data['test'].x,
								edge_index=self.data['test'].edge_index,
								edge_pos_index=self.data['test'].edge_pos_index,
								edge_type= self.data['test'].edge_type ,
							    edge_sim=self.data['test'].edge_sim,
								label=self.label['test'])

			y_true_fold = self.label['test'].detach().cpu().numpy().astype(int).ravel()
			#y_score_fold = self.test_pred.astype(float).ravel()
			y_score_fold = self.test_pred.detach().cpu().numpy().astype(float).ravel()
			cv_y_trues.append(y_true_fold)
			cv_y_scores.append(y_score_fold)

			test_pred_label = self.test_pred.detach().cpu().numpy() > 0.5
			temp_label = self.label['test'] > 0.5
			test_acc = accuracy_score(test_pred_label, temp_label.cpu().numpy())
			print("Test Acc:" , test_acc)
			fpr, tpr, roc_auc, accuracy, recall, f1, precision, ap_score,specificity,mcc = all_eval(self.label['test'].cpu().numpy(), self.test_pred.detach().cpu().numpy())
			fold_metrics['fpr'][fold] = fpr
			fold_metrics['tpr'][fold] = tpr
			fold_metrics['roc_auc'][fold] = roc_auc
			fold_metrics['accuracy'][fold] = accuracy
			fold_metrics['recall'][fold] = recall
			fold_metrics['f1'][fold] = f1
			fold_metrics['precision'][fold] = precision
			fold_metrics['ap_score'][fold] = ap_score
			fold_metrics['specificity'][fold] = specificity
			fold_metrics['mcc'][fold] = mcc
		get_average_metrics(fold_metrics)
		save_fold_metrics_to_csv(fold_metrics)
		# plt_PR(self.p.nfold, fold_metrics['recall'], fold_metrics['precision'], fold_metrics['ap_score'])
		# plt_ROC(self.p.nfold, fold_metrics['fpr'], fold_metrics['tpr'], fold_metrics['roc_auc'])
		plot_curve(cv_y_trues,cv_y_scores)
		plt.show()





if __name__ == '__main__':
	parser = argparse.ArgumentParser(description='Parser For Arguments', formatter_class=argparse.ArgumentDefaultsHelpFormatter)

	parser.add_argument('-name',		default='testrun',					help='Set run name for saving/restoring models')
	parser.add_argument('-data',		dest='dataset',         default='9905',            help='Dataset to use, default: FB15k-237')
	parser.add_argument('-nfold', dest= 'nfold', type=int , default='5', help='n fold cross evaluate')
	parser.add_argument('-batch',           dest='batch_size',      default=256,    type=int,       help='Batch size')
	parser.add_argument('-gamma',		type=float,             default=40.0,			help='Margin')
	parser.add_argument('-gpu',		type=str,               default='0',			help='Set GPU Ids : Eg: For CPU = -1, For Single GPU = 0')
	parser.add_argument('-epoch',		dest='max_epochs', 	type=int,       default=150,  	help='Number of epochs')
	parser.add_argument('-l2',		type=float,             default=5e-4,			help='L2 Regularization for Optimizer')
	parser.add_argument('-lr',		type=float,             default=0.001,			help='Starting Learning Rate')
	parser.add_argument('-lbl_smooth',      dest='lbl_smooth',	type=float,     default=0.1,	help='Label Smoothing')
	parser.add_argument('-num_workers',	type=int,               default=10,                     help='Number of processes to construct batches')
	parser.add_argument('-seed',            dest='seed',            default=520,  type=int,     	help='Seed for randomization')

	parser.add_argument('-restore',         dest='restore',         action='store_true',            help='Restore from the previously saved model')
	parser.add_argument('-bias',            dest='bias',            action='store_true',            help='Whether to use bias in the model')
	parser.add_argument('-patience', dest='patience', default=20, type=int,help='Number of Max epoch acc not increase')
	parser.add_argument('-num_bases',	dest='num_bases', 	default=-1,   	type=int, 	help='Number of basis relation vectors to use')
	parser.add_argument('-init_dim',	dest='init_dim',	default=512,	type=int,	help='Initial dimension size for entities and relations')
	parser.add_argument('-gcn_dim',	  	dest='gcn_dim', 	default=512,   	type=int, 	help='Number of hidden units in GCN')
	parser.add_argument('-embed_dim',	dest='embed_dim', 	default=512,   type=int, 	help='Embedding dimension to give as input to score function')
	parser.add_argument('-gcn_layer',	dest='gcn_layer', 	default=3,   	type=int, 	help='Number of GCN Layers to use')
	parser.add_argument('-gcn_drop',	dest='dropout', 	default=0.2,  	type=float,	help='Dropout to use in GCN Layer')

	# classifier hyperparameters
	# RotatE specific hyperparameters
	parser.add_argument('-g', '--gamma', default=12.0, type=float)
	parser.add_argument('-magin', '--margin', default=6.0, type=float)
	parser.add_argument('-trans_epoch', '--trans_epoch', default=0 , type=int , help = 'epoch of RotatE')

	parser.add_argument('-logdir',          dest='log_dir',         default='./log/',               help='Log directory')
	parser.add_argument('-config',          dest='config_dir',      default='./config/',            help='Config directory')
	#CompGCN specific hyperparameters
	parser.add_argument('-opn', dest='opn', default='corr', help='Composition Operation to be used in CompGCN')
	parser.add_argument('-hid_drop', dest='hid_drop', default=0.2, type=float, help='Dropout after CompGCN')
	parser.add_argument('-feat_drop', dest='feat_drop', default=0.2, type=float, help='Dropout after CompGCN')


	args = parser.parse_args()

	if not args.restore: args.name = args.name+ '_' + time.strftime('%d_%m_%Y') + '_' + time.strftime('%H_%M_%S')

	set_gpu(args.gpu)
	set_seed(args.seed)

	model = Runner(args)
	model.fit()
