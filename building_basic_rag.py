KNOWLEDGE_BASE = """Machine learning
Jan Kieselera
aKIT, Karlsruhe, Germany
Advanced machine learning techniques have become ubiquitous: from computer vision algorithms
found on a plethora of small devices such as cameras or smartphones to the recent rise of tremen-
dously powerful large language models. Also in high energy particle physics, these techniques have
become essential and have led to a significant increase in physics reach, from simple feed-forward
algorithms used to distinguish signal and background processes to more complex neural networks
that utilise the underlying physics structure of the data. This section will cover the basics of neural
networks and their training and will then discuss examples of the building blocks that make up
modern machine learning algorithms, aiming to provide a tool box for their further application in
physics analyses.
1 Basic principles . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 190
1.1 Training . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 191
2 Exploiting the structure . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 196
2.1 Convolutional neural networks . . . . . . . . . . . . . . . . . . . . . . . . . . 197
2.2 Attention and transformers . . . . . . . . . . . . . . . . . . . . . . . . . . . . 201
2.3 Graph neural networks . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 206
3 Examples for advanced applications in HEP . . . . . . . . . . . . . . . . . . . . . . . 208
4 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 211
These lecture notes give a short overview of the basic principles of machine learning, exclusively
focusing on deep learning. They also cover neural network building blocks adapting to the structure of
the data that should be processed by the algorithms and discuss examples of applications in high energy
physics. There is already a large amount of literature covering these topics and reliable and well curated
material on the internet, in particular for the basic principles, which is why the overview here is kept short
and aims to give an intuitive understanding of the ideas behind the covered machine learning techniques.
A very concise, yet rather comprehensive summary of the basic principles and neural network building
blocks can be found for example in Ref. [1], also containing references to the relevant publications. In
principle, the material that is worth covering in this context would correspond to at least one full course.
Therefore, only a few examples of relevant methods and techniques are discussed here with the intent
that they could serve as a stepping stone towards a more in-depth study of the subject or as a starting
point for applications of deep neural networks to physics studies. For the latter, knowing in particular
what it means to exploit the structure of the data in the architecture of the neural network is useful, which
is why this part will receive the most focus.
This chapter should be cited as: Machine learning, Jan Kieseler, DOI: 10.23730/CYRSP-2025-009.189,
in: Proceedings of the 2023 European School of High-Energy Physics,
CERN Yellow Reports: School Proceedings, CERN-2025-009, DOI: 10.23730/CYRSP-2025-009, p.189.
© CERN, 2025. Published by CERN under the Creative Commons Attribution 4.0 license.
189
1 Basic principles
The most basic building block of a neural network is a dense neural network layer. The operation a dense
layer φperforms given the input vector x can be described by a weight matrix !, a bias vector b and an
activation function ✓:
h = φ(x) = ✓(! x + b), (1)
where h is the output vector. The parameters of ! as well as b are free parameters and are learned during
the neural network training through gradient descent, covered in more detail later, where the learnable
parameters are updated such that the difference between the neural network output and the desired true
output is minimised. The weight matrix ! can change the dimensionality of the output with respect to
the input. A deep feed-forward neural network, also referred to as multi-layer perceptron (MLP), can be
built by stacking these dense neural network layers, where each layer k passes on its output to the next
(k + 1), in other words:
h(k+1)(h(k)) = ✓(!k+1h(k) + bk+1). (2)
This equation recursively defines an MLP, also depicted in Figure 1, where the information is passed
from an input layer through hidden layers to the output layer. At each layer, an element of the (hidden)
representation is also often referred to as node. By learning the free parameters of that model, an MLP
can act as a universal function approximator.
Fig. 1: A sketch of a feed-forward neural network, or multi-layer perceptron. Each node is illustrated by
a circle and weights are illustrated by connections. Activation functions and bias vectors are omitted.
An activation function ✓appearing in each layer is needed to enable the neural network to describe
non-linear dependencies. This can easily be verified if ✓is omitted:
h(k+1)(h(k)) = !k+1h(k) + bk+1 = !k+1
⇣
!kh(k−1) + bk
⌘
+ bk+1. (3)
Setting ! = !k+1!k and b = !k+1bk + bk+1 , the operation of network layer k and k + 1 can be
reduced to one operation. Recursively applied to a neural network of arbitrary depth, this would allow to
represent a neural network of arbitrary depth by a single linear operation, limiting the set of functions it
can approximate, the expressivity, significantly.
While the only conceptual requirement for the activation function in a hidden layer is that it is
non-linear, in practice, there are some restrictions: it should provide numerically stable output and a
190
CERN Yellow Reports: School Proceedings, CERN-2025-009
numerically stable gradient. As it will be applied many times within the neural network it should also
be computationally simple and it should not significantly scale the hidden representations, which could
lead to vanishing or exploding outputs and gradients. Therefore, typical activation functions are applied
element wise to the vectors and have a derivative of about one at zero. Two often used examples are tanh,
RELU and ELU:
RELU(x) = max(x, 0) (4)
ELU(x) = ex −1 0 > x
x 0 x (5)
In most cases, the exact choice of the hidden-layer activation functions does not have a large impact on
the final result. A more comprehensive survey can be found e.g. in Ref. [2].
1.1 Training
Fig. 2: Activation of a single node in the neural network.
Keeping variance of the inputs, the hidden layers, and the outputs within reasonable constraints is
useful for a fast convergence of the training process. This is very similar to practical considerations when
performing fits of a functional form to data points (e.g. discussed in Chapter Practical Statistics), where
also well chosen start parameters as well as reasonably defined parameter ranges help the fit to converge.
Therefore, also the input data x is typically normalised, such that the values have approximately a mean
of zero and a variance of one. Assuming N inputs that are uncorrelated and normal distributed, the
distribution at the red node in Figure 2 would also correspond to a normal distribution, with a variance
of N . To avoid that the variance increases in a similar manner with each layer, the weights !1 of the
first hidden layer can be initialised also following a normal distribution, but scaled by 1/pN , such
that the variance remains one. This choice is referred to as Glorot initialisation [3]. Since also the
activation function is applied before feeding the output to the next layer, it is often beneficial to chose
initialisation and activation functions that preserve this property, at least to a good approximation. For
example, Glorot can be paired with a tanh activation function, while ELU and RELU can be paired with
He initialisation [4].
To train the parameters of the neural network, a cost (or loss) function needs to be defined. This
function quantifies how well the neural network approximates the desired output, given a set of weights.
An example is a classic linear regression, where the parameters a and b of a function f (x) = ax + b are
191
fit to data points. As discussed in Chapter Practical Statistics, this can be done e.g. by using the least
square method or through a χ2 minimisation. In the context of neural networks, the mean of the least
squares or the χ2 define a loss function for fitting the parameters a and b. In both cases, the value of
the function f (x) is compared to the true value of y for each point and the (weighted) mean difference
is minimised. The training of a neural network follows the exact same principle, but with orders of
magnitude more free parameters and typically with a larger set of training points (or data set). One of
the most common used loss functions for regression tasks is the mean-squared error (MSE) loss, in this
case evaluated for the neural network Φ:
min 1/N
NX
i
�(Φ(!, xi) −yi)2�= min MSE(Φ(!, x), y). (6)
Here, x, y, and ! represent all points or all weights respectively. In this case, the neural network should
not have a restricted output range, which is why the output layer should have no activation (also referred
to as linear activation). In this context, it is important to make the connection to the origin of choosing
the MSE loss or a χ2: the network output is expected to follow a Gaussian likelihood, and therefore
minimising the loss function corresponds to minimising the negative log-likelihood that is representative
of the problem.
Another prominent task for a neural network is classification, e.g. for distinguishing cat pictures
from dog pictures, or signal events from background events. This is a binary classification problem,
where the probability for a sample to be identified by the neural network corresponds to a Bernoulli
process. With ˆy =: Φ(!, x), the probability for a single sample to be identified by the neural network
becomes:
P (ˆy, y) = ˆyy(1 −ˆy)1−y (7)
There, the likelihood for N independent samples factorises as
⇧Nl=1(ˆy(l))y(l)
(1 −ˆy(l))(1−y(l)) (8)
and the negative logarithm becomes:
NX
l
⇣
y(l) log(ˆy(l)) + (1 −y(l)) log(1 −ˆy(l))
⌘
, (9)
which is the expression for the binary cross entropy loss used to train binary classification neural net-
works. Since the probability is strictly defined between zero and one, the activation function for the
output layer of the neural network also needs to be bound to the same interval. For this purpose, a
sigmoid activation is used for the output layer:
✓sigmoid(x) = 1/(1 + e−x). (10)
In general, this underlines that the choice of the loss function is defined by the output distribution the
network is expected to have. In many cases it can be beneficial to either adapt the loss function or redefine
the output of the neural network. One example would be if a neural network should be trained to refine
192
CERN Yellow Reports: School Proceedings, CERN-2025-009
the momentum estimate of a reconstructed jet. Here it can be more beneficial to learn a correction to
the unrefined momentum estimate, approximately Gaussian distributed with a mean around one, than to
learn to estimate the corrected energy directly, realistically covering an interval that spans two orders of
magnitude.
Finally, the training of the neural network is performed using (variants of) gradient descent. Gra-
dient descent is a well established step-wise robust minimisation method, where the parameters of the
neural network (or a function) are updated using the gradient of the loss function with respect to the
parameters:
!(s+1) = !(s) −⌘r!(s)L
⇣
Φ(!(s), x), y"""



from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from typing import List, Optional
from dotenv import load_dotenv
import tempfile

from langchain.chat_models import init_chat_model

load_dotenv()

embedding_model = HuggingFaceEmbeddings(model = 'sentence-transformers/all-MiniLM-L6-v2')

def create_knowledgebase():
    "create sa vector store"
    splitter = RecursiveCharacterTextSplitter(chunk_size = 500,chunk_overlap = 50)
    doc = Document(page_content=KNOWLEDGE_BASE,
                   metadata = {'source':'langchain_knowledge_base.md'})
    chunks = splitter.split_documents([doc])

    #create vector store
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=tempfile.mkdtemp()
    )
    return vector_store

def demo_basic_rag():
    vector_store = create_knowledgebase()
    retriever = vector_store.as_retriever(search_type = 'similarity',search_kwargs = {'k':2})
    llm = init_chat_model(model = "llama-3.3-70b-versatile",
                          model_provider="groq",
                          temperature=0.2 )
    """better way from langchain_groq import ChatGroq
        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.2,
        )"""

    #rag prompt template
    prompt = PromptTemplate.from_template(
        '''Answer the following question only on the following context:
        {context}
        Question: {question}
        Answer:

        Make shure to answer in a concise manner,
        and if you don't know the  answer , just say "I don't know"
'''    )

    #function for formAate retrived document
    def format_docs(docs:list[Document]) -> str:
        return "\n\n".join([doc.page_content for doc in docs])

    #rag chain
    rag_chain = (
        {'context':retriever| format_docs,"question":RunnablePassthrough()}
        |prompt
        | llm
        | StrOutputParser()
    )

    questions = ['what is thwe Machine learning in physic?',
                 'what is cern?',
                 'what is particle?',
                 ]

    print("basic RAG demo")
    for q in questions:
        answer =rag_chain.invoke(q)
        print(f"Q:{q}")
        print(f"A:{answer}\n")

if __name__ == '__main__':
    demo_basic_rag()
