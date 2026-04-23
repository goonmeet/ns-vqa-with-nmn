import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable

use_cuda = torch.cuda.is_available()

class FindModule(nn.Module):
    '''
    Mapping image_feat_grid X text_param ->att.grid
    (N,D_image,H,W) X (N,1,D_text) --> [N,1,H,W]
    '''
    def __init__(self, H_feat, W_feat, D_im_feat, D_txt_feat, Att_map_dim=512, Batch_size=1):
        super(FindModule,self).__init__()

        self.N = Batch_size
        self.H = H_feat
        self.W = W_feat
        self.D_im = D_im_feat
        self.D_txt = D_txt_feat
        self.Att_map_dim = Att_map_dim

        self.conv1 = nn.Conv2d(self.D_im, Att_map_dim, kernel_size=1)
        self.conv2 = nn.Conv2d(Att_map_dim, 1, kernel_size=1)
        # self.textfc = nn.Linear(text_dim, map_dim)
        self.textfc = nn.Linear(D_txt_feat, self.W)


        '''
        # Implementation:
        #   1. Elementwise multiplication between image_feat_grid and text_param
        #   2. L2-normalization
        #   3. Linear classification
        with tf.variable_scope(self.module_variable_scope):
            with tf.variable_scope(scope, reuse=reuse):
                image_shape = tf.shape(image_feat_grid)
                N = tf.shape(time_idx)[0]
                H = image_shape[1]
                W = image_shape[2]
                D_im = image_feat_grid.get_shape().as_list()[-1]
                D_txt = text_param.get_shape().as_list()[-1]

                # image_feat_mapped has shape [N, H, W, map_dim]
                image_feat_mapped = _1x1_conv('conv_image', image_feat_grid,
                                              output_dim=map_dim)

                text_param_mapped = fc('fc_text', text_param, output_dim=map_dim)
                text_param_mapped = tf.reshape(text_param_mapped, to_T([N, 1, 1, map_dim]))

                eltwise_mult = tf.nn.l2_normalize(image_feat_mapped * text_param_mapped, 3)
                att_grid = _1x1_conv('conv_eltwise', eltwise_mult, output_dim=1)

        att_grid.set_shape(self.att_shape)
        return att_grid
        '''

    def forward(self, input_image_feat, input_text, input_image_attention1=None, input_image_attention2=None):
        image_mapped = self.conv1(input_image_feat)  #(N, map_dim, H, W)
        text_mapped = self.textfc(input_text).view(-1, self.map_dim,1,1).expand_as(image_mapped)
        elmtwize_mult = image_mapped * text_mapped
        elmtwize_mult = F.normalize(elmtwize_mult, p=2, dim=1) #(N, map_dim, H, W)
        att_grid = self.conv2(elmtwize_mult) #(N, 1, H, W)
        return att_grid

    # def FindModule(self, time_idx, batch_idx, map_dim=250, scope='FindModule',
    #     reuse=True):
    #     # In TF Fold, batch_idx and time_idx are both [N_batch, 1] tensors
    #
    #     image_feat_grid = self._slice_image_feat_grid(batch_idx)
    #     text_param = self._slice_word_vecs(time_idx, batch_idx)
    #     # Mapping: image_feat_grid x text_param -> att_grid
    #     # Input:
    #     #   image_feat_grid: [N, H, W, D_im]
    #     #   text_param: [N, D_txt]
    #     # Output:
    #     #   att_grid: [N, H, W, 1]
    #     #
    #     # Implementation:
    #     #   1. Elementwise multiplication between image_feat_grid and text_param
    #     #   2. L2-normalization
    #     #   3. Linear classification
    #     with tf.variable_scope(self.module_variable_scope):
    #         with tf.variable_scope(scope, reuse=reuse):
    #             image_shape = tf.shape(image_feat_grid)
    #             N = tf.shape(time_idx)[0]
    #             H = image_shape[1]
    #             W = image_shape[2]
    #             D_im = image_feat_grid.get_shape().as_list()[-1]
    #             D_txt = text_param.get_shape().as_list()[-1]
    #
    #             # image_feat_mapped has shape [N, H, W, map_dim]
    #             image_feat_mapped = _1x1_conv('conv_image', image_feat_grid,
    #                                           output_dim=map_dim)
    #
    #             text_param_mapped = fc('fc_text', text_param, output_dim=map_dim)
    #             text_param_mapped = tf.reshape(text_param_mapped, to_T([N, 1, 1, map_dim]))
    #
    #             eltwise_mult = tf.nn.l2_normalize(image_feat_mapped * text_param_mapped, 3)
    #             att_grid = _1x1_conv('conv_eltwise', eltwise_mult, output_dim=1)
    #
    #     att_grid.set_shape(self.att_shape)
    #     return att_grid
